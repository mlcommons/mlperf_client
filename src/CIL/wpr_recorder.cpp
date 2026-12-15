#ifdef _WIN32
#include "wpr_recorder.h"
#include <windows.h>
#include <sstream>
#include <fstream>
#include <filesystem>
#include <string>
#include <iomanip>
#include <algorithm>
#include <cmath>
#include <nlohmann/json.hpp>
#include "utils.h"

namespace cil {

// Minimum number of CSV columns required to parse a disk I/O row:
// 0: IO Type, 1: Start Time (us), 2: End Time (us), 3: IO Time (us),
// 4: Disk SrvT (us), 5: IO Size (bytes), 6: Byte Offset.
constexpr size_t kMinCsvColumns = 7;

const std::string WPRRecorder::kProfileDiskIO = "diskio";

// Reuse the runner's logger so WPR output lands on the same console and log
// files. An undeclared logger would inherit <root>, which has no console or
// WARN appender, and the messages would be dropped.
const log4cxx::LoggerPtr& WPRRecorder::GetLogger() {
  static const log4cxx::LoggerPtr logger =
      log4cxx::Logger::getLogger("SystemController");
  return logger;
}

void WPRRecorder::LogError(const std::string& message) const {
  LOG4CXX_ERROR(GetLogger(), "[WPR] ERROR: " << message);
}

void WPRRecorder::LogWarning(const std::string& message) const {
  LOG4CXX_WARN(GetLogger(), "[WPR] WARNING: " << message);
}

WPRRecorder::WPRRecorder() : is_recording_(false) {
  std::filesystem::path root_dir = utils::GetRootDirectory();
  output_directory_ = (root_dir / "wpr_traces").string();
}

WPRRecorder::~WPRRecorder() {
  if (is_recording_) {
    StopRecording();
  }
}

bool WPRRecorder::Initialize() {
  last_error_.clear();
  
  STARTUPINFOA si = {sizeof(si)};
  PROCESS_INFORMATION pi;
  SECURITY_ATTRIBUTES sa = {sizeof(sa), NULL, TRUE};
  
  HANDLE hReadPipe, hWritePipe;
  if (!CreatePipe(&hReadPipe, &hWritePipe, &sa, 0)) {
    std::ostringstream oss;
    oss << "Failed to create pipe: " << ::GetLastError();
    last_error_ = oss.str();
    LogError(last_error_);
    return false;
  }
  
  SetHandleInformation(hReadPipe, HANDLE_FLAG_INHERIT, 0);
  
  si.hStdError = hWritePipe;
  si.hStdOutput = hWritePipe;
  si.dwFlags |= STARTF_USESTDHANDLES;
  
  char cmd[] = "wpr -status";
  
  if (!CreateProcessA(
      NULL,
      cmd,
      NULL, NULL, TRUE,
      CREATE_NO_WINDOW, NULL, NULL, &si, &pi)) {
    DWORD error = ::GetLastError();
    CloseHandle(hReadPipe);
    CloseHandle(hWritePipe);
    
    // Error 2 (ERROR_FILE_NOT_FOUND) means wpr.exe is not in PATH
    if (error == 2) {
      last_error_ = "WPR (wpr.exe) not found. Please install Windows Performance Toolkit.";
    } else {
      std::ostringstream oss;
      oss << "Failed to execute WPR: " << error;
      last_error_ = oss.str();
    }
    LogError(last_error_);
    return false;
  }
  
  DWORD wait_result = WaitForSingleObject(pi.hProcess, 5000);

  // If the wait timed out, the child is still alive and the pipe will never hit
  // EOF, so reading it below would block indefinitely. Terminate the process
  // and bail out before attempting to read the pipe.
  if (wait_result != WAIT_OBJECT_0) {
    TerminateProcess(pi.hProcess, 1);
    WaitForSingleObject(pi.hProcess, 1000);

    CloseHandle(pi.hProcess);
    CloseHandle(pi.hThread);
    CloseHandle(hReadPipe);
    CloseHandle(hWritePipe);

    std::ostringstream oss;
    oss << "WPR status check timed out (wait_result: " << wait_result << ")";
    last_error_ = oss.str();
    LogError(last_error_);
    return false;
  }

  DWORD exit_code;
  GetExitCodeProcess(pi.hProcess, &exit_code);
  
  // IMPORTANT: Close the parent's copy of the write end BEFORE reading. The
  // child process inherits its own copy of hWritePipe; if the parent keeps its
  // copy open, ReadFile below never sees EOF and blocks forever (deadlock).
  CloseHandle(hWritePipe);
  
  // Read the captured output from the pipe. The exit code of `wpr -status` is
  // always 0 regardless of whether WPR is recording, so the recording state can
  // only be determined from the command's text output.
  std::string status_output;
  {
    char buffer[4096];
    DWORD bytes_read = 0;
    while (ReadFile(hReadPipe, buffer, sizeof(buffer) - 1, &bytes_read, NULL) &&
           bytes_read > 0) {
      buffer[bytes_read] = '\0';
      status_output += buffer;
    }
  }
  
  CloseHandle(pi.hProcess);
  CloseHandle(pi.hThread);
  CloseHandle(hReadPipe);
  
  // Exit code > 1 means wpr.exe could not report its status.
  if (exit_code > 1) {
    last_error_ = "WPR status check failed";
    LogError(last_error_);
    return false;
  }
  
  // `wpr -status` prints "recording is in progress" only while a session is
  // active.
  const bool is_recording =
      status_output.find("recording is in progress") != std::string::npos;
  
  // A session left over from a previous run would make `wpr -start` fail.
  if (is_recording && !CancelRecording()) {
    return false;
  }
  
  return true;
}

bool WPRRecorder::StartRecording(const std::string& profile, const std::string& output_file) {
  if (is_recording_) {
    last_error_ = "Recording already in progress";
    LogError(last_error_);
    return false;
  }

  current_profile_ = profile;

  current_output_filename_ = output_file;
  if (current_output_filename_.empty()) {
    auto now = std::chrono::system_clock::now();
    auto time_t = std::chrono::system_clock::to_time_t(now);
    std::tm local_tm{};
    localtime_s(&local_tm, &time_t);
    std::stringstream ss;
    ss << "wpr_trace_" << std::put_time(&local_tm,
                                        "%Y%m%d_%H%M%S") << ".etl";
    current_output_filename_ = ss.str();
  }

  std::stringstream cmd;
  cmd << "wpr -start " << profile;
  std::string cmd_str = cmd.str();

  STARTUPINFOA si = {sizeof(si)};
  PROCESS_INFORMATION pi;
  
  if (!CreateProcessA(
      NULL,
      cmd_str.data(),
      NULL, NULL, FALSE,
      CREATE_NO_WINDOW, NULL, NULL, &si, &pi)) {
    std::ostringstream oss;
    oss << "Failed to start WPR: " << ::GetLastError();
    last_error_ = oss.str();
    LogError(last_error_);
    return false;
  }

  DWORD wait_result = WaitForSingleObject(pi.hProcess, 5000);

  DWORD exit_code;
  GetExitCodeProcess(pi.hProcess, &exit_code);

  CloseHandle(pi.hProcess);
  CloseHandle(pi.hThread);

  if (wait_result != WAIT_OBJECT_0) {
    std::ostringstream oss;
    oss << "WPR start command timed out (wait_result: " << wait_result << ")";
    last_error_ = oss.str();
    LogError(last_error_);
    return false;
  }

  if (exit_code != 0) {
    last_error_ = "WPR start command failed";
    LogError(last_error_);
    return false;
  }

  is_recording_ = true;
  return true;
}

bool WPRRecorder::StopRecording() {
  if (!is_recording_) {
    last_error_ = "No recording in progress";
    LogError(last_error_);
    return false;
  }

  try {
    std::filesystem::create_directories(output_directory_);
  } catch (const std::filesystem::filesystem_error& e) {
    last_error_ = "Failed to create output directory: " + std::string(e.what());
    LogError(last_error_);
    return false;
  }

  std::filesystem::path full_path =
      std::filesystem::path(output_directory_) / current_output_filename_;

  std::stringstream cmd;
  cmd << "wpr -stop \"" << full_path.string() << "\"";
  std::string cmd_str = cmd.str();

  STARTUPINFOA si = {sizeof(si)};
  PROCESS_INFORMATION pi;
  
  if (!CreateProcessA(
      NULL,
      cmd_str.data(),
      NULL, NULL, FALSE,
      CREATE_NO_WINDOW, NULL, NULL, &si, &pi)) {
    DWORD error = ::GetLastError();
    std::ostringstream oss;
    oss << "Failed to stop WPR: CreateProcess error " << error;
    last_error_ = oss.str();
    LogError(last_error_);
    is_recording_ = false;
    return false;
  }

  DWORD wait_result = WaitForSingleObject(pi.hProcess, 300000);  // 5 min

  if (wait_result != WAIT_OBJECT_0) {
    std::ostringstream oss;
    oss << "WPR stop command timed out (wait_result: " << wait_result << ")";
    last_error_ = oss.str();
    LogError(last_error_);
    CloseHandle(pi.hProcess);
    CloseHandle(pi.hThread);
    is_recording_ = false;
    return false;
  }

  // Get the exit code (only valid after the process has exited)
  DWORD exit_code;
  GetExitCodeProcess(pi.hProcess, &exit_code);

  CloseHandle(pi.hProcess);
  CloseHandle(pi.hThread);

  if (exit_code != 0) {
    last_error_ = "WPR stop command failed";
    LogError(last_error_);
    is_recording_ = false;
    return false;
  }

  is_recording_ = false;

  if (!std::filesystem::exists(full_path)) {
    LogWarning("Trace file was not created at expected location: " +
               full_path.string());
  }

  return true;
}

bool WPRRecorder::CancelRecording() {
  last_error_.clear();

  STARTUPINFOA si = {sizeof(si)};
  PROCESS_INFORMATION pi;

  char cmd_cancel[] = "wpr -cancel";

  if (!CreateProcessA(NULL, cmd_cancel, NULL, NULL, FALSE, CREATE_NO_WINDOW,
                      NULL, NULL, &si, &pi)) {
    std::ostringstream oss;
    oss << "Failed to cancel WPR recording: " << ::GetLastError();
    last_error_ = oss.str();
    LogError(last_error_);
    return false;
  }

  DWORD wait_result = WaitForSingleObject(pi.hProcess, 10000);

  DWORD exit_code = 0;
  if (wait_result == WAIT_OBJECT_0) GetExitCodeProcess(pi.hProcess, &exit_code);

  CloseHandle(pi.hProcess);
  CloseHandle(pi.hThread);

  if (wait_result != WAIT_OBJECT_0) {
    std::ostringstream oss;
    oss << "WPR cancel command timed out (wait_result: " << wait_result << ")";
    last_error_ = oss.str();
    LogError(last_error_);
    return false;
  }

  if (exit_code != 0) {
    last_error_ = "Failed to cancel the existing WPR recording";
    LogError(last_error_);
    return false;
  }

  is_recording_ = false;
  return true;
}

bool WPRRecorder::ConvertETLToCSV(const std::string& etl_file) {
  // Accept either a bare filename or an already-absolute path.
  std::filesystem::path etl_path(etl_file);
  std::filesystem::path etl_full_path =
      etl_path.is_absolute() ? etl_path
                             : std::filesystem::path(output_directory_) / etl_path;
  std::filesystem::path csv_full_path = etl_full_path;
  csv_full_path.replace_extension(".csv");

  // xperf expects backslashes.
  std::string etl_path_str = etl_full_path.string();
  std::replace(etl_path_str.begin(), etl_path_str.end(), '/', '\\');

  std::string csv_path_str = csv_full_path.string();
  std::replace(csv_path_str.begin(), csv_path_str.end(), '/', '\\');

  std::stringstream cmd;
  cmd << "xperf -i \"" << etl_path_str << "\" -o \"" << csv_path_str << "\" -a diskio -detail";
  std::string cmd_str = cmd.str();

  STARTUPINFOA si = {sizeof(si)};
  PROCESS_INFORMATION pi;

  if (!CreateProcessA(
      NULL,
      cmd_str.data(),
      NULL, NULL, FALSE,
      CREATE_NO_WINDOW, NULL, NULL, &si, &pi)) {
    std::ostringstream oss;
    oss << "Failed to convert ETL to CSV (CreateProcessA): " << ::GetLastError();
    last_error_ = oss.str();
    LogError(last_error_);
    return false;
  }

  DWORD wait_result = WaitForSingleObject(pi.hProcess, 300000);  // 5 min

  if (wait_result != WAIT_OBJECT_0) {
    std::ostringstream oss;
    oss << "xperf command timed out (wait_result: " << wait_result << ")";
    last_error_ = oss.str();
    LogError(last_error_);
    CloseHandle(pi.hProcess);
    CloseHandle(pi.hThread);
    return false;
  }

  // Only valid once the process has exited.
  DWORD exit_code;
  GetExitCodeProcess(pi.hProcess, &exit_code);

  CloseHandle(pi.hProcess);
  CloseHandle(pi.hThread);

  if (exit_code != 0) {
    last_error_ = "xperf command failed";
    LogError(last_error_ +
             "\n  Common causes:"
             "\n    - ETL file is corrupted or incomplete"
             "\n    - ETL file is locked by another process"
             "\n    - Insufficient permissions to read/write the file"
             "\n    - Trace session is still active");
    return false;
  }

  if (!std::filesystem::exists(csv_full_path)) {
    last_error_ = "CSV file was not created: " + csv_full_path.string();
    LogError(last_error_);
    return false;
  }

  return true;
}

// xperf emits a metadata preamble of variable length before the column header,
// so the header is detected by content. The layout is profile-specific; for an
// unknown profile the first non-empty line is treated as the header.
bool WPRRecorder::IsCsvHeaderRow(const std::string& line) const {
  if (line.empty()) {
    return false;
  }

  if (current_profile_ == kProfileDiskIO) {
    return line.find("IO Type") != std::string::npos &&
           line.find("Start Time") != std::string::npos;
  }

  // Unknown profile layout: first non-empty line is the best guess.
  return true;
}

bool WPRRecorder::ShouldIncludeProcess(const std::string& process_name) const {
  if (!metrics_config_.enable_process_filtering) return true;

  return metrics_config_.MatchesProcessPattern(process_name);
}

// Returns false only on file errors; zero matched rows is still success, so the
// caller can distinguish "nothing to analyze" from a write failure.
bool WPRRecorder::CreateFilteredCSV(const std::string& original_csv,
                                    const std::string& filtered_csv,
                                    int* matched_rows_out) {
  if (matched_rows_out != nullptr) {
    *matched_rows_out = 0;
  }
 
  std::ifstream in_file(original_csv);
  if (!in_file.is_open()) {
    last_error_ = "Failed to open original CSV: " + original_csv;
    return false;
  }

  std::ofstream out_file(filtered_csv);
  if (!out_file.is_open()) {
    last_error_ = "Failed to create filtered CSV: " + filtered_csv;
    return false;
  }

  std::string line;
  int kept_rows = 0;

  // Scan forward to the column-header row. xperf emits a metadata preamble
  // of variable length before the header, so detect it by content.
  bool header_found = false;
  while (std::getline(in_file, line)) {
    if (IsCsvHeaderRow(line)) {
      out_file << line << "\n";
      header_found = true;
      break;
    }
  }

  if (!header_found) {
    last_error_ = "Column header row not found in CSV: " + original_csv;
    LogError(last_error_);
    return false;
  }

  while (std::getline(in_file, line)) {
    if (line.empty()) {
      continue;
    }

    // Parse CSV line respecting quoted fields. Process names may contain
    // commas (e.g. "C:\Program Files\app.exe, 1234"), so a naive split on ','
    // would misalign the columns. Extract column 13 (Process Name) honoring
    // double-quoted fields and escaped quotes ("").
    std::string process_name;
    {
      size_t pos = 0;
      int col = 0;
      while (col <= 13 && pos <= line.size()) {
        while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t')) {
          pos++;
        }

        std::string field;
        if (pos < line.size() && line[pos] == '"') {
          pos++;
          while (pos < line.size()) {
            if (line[pos] == '"') {
              if (pos + 1 < line.size() && line[pos + 1] == '"') {
                field += '"';  // escaped quote
                pos += 2;
              } else {
                pos++;  // closing quote
                break;
              }
            } else {
              field += line[pos];
              pos++;
            }
          }
        } else {
          while (pos < line.size() && line[pos] != ',') {
            field += line[pos];
            pos++;
          }
        }

        if (col == 13) {
          process_name = field;
        }

        if (pos < line.size() && line[pos] == ',') {
          pos++;
        }
        col++;
      }
    }
    process_name.erase(0, process_name.find_first_not_of(" \t\r\n"));
    process_name.erase(process_name.find_last_not_of(" \t\r\n") + 1);

    if (ShouldIncludeProcess(process_name)) {
      out_file << line << "\n";
      kept_rows++;
    }
  }

  in_file.close();
  out_file.close();

  if (matched_rows_out != nullptr) {
    *matched_rows_out = kept_rows;
  }

  if (kept_rows == 0) {
    LogWarning(
        "No MLPerf process I/Os found in CSV! Check process filter patterns "
        "in configuration.");
  }

  return true;
}

std::string WPRRecorder::FormatBytes(double bytes) const {
  const char* units[] = {"B", "KB", "MB", "GB", "TB"};
  int unit_index = 0;
  
  while (bytes >= 1024.0 && unit_index < 4) {
    bytes /= 1024.0;
    unit_index++;
  }
  
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(2) << bytes << " " << units[unit_index];
  return oss.str();
}

// Type 7 (R-7) percentile, as used by NumPy, R and Excel PERCENTILE.INC.
double WPRRecorder::CalculatePercentile(const std::vector<double>& values, double percentile) const {
  if (values.empty()) return 0.0;
  if (percentile < 0.0 || percentile > 1.0) return 0.0;
  
  std::vector<double> sorted = values;
  std::sort(sorted.begin(), sorted.end());
  
  size_t n = sorted.size();
  
  if (n == 1) return sorted[0];
  
  // h = (n-1)*p + 1, then linear interpolation between the two neighbours.
  double h = (n - 1) * percentile + 1;
  size_t h_floor = static_cast<size_t>(std::floor(h)) - 1;
  size_t h_ceil = static_cast<size_t>(std::ceil(h)) - 1;
  double remainder = h - std::floor(h);
  
  if (h_ceil >= n) h_ceil = n - 1;
  if (h_floor >= n) h_floor = n - 1;
  
  return sorted[h_floor] + remainder * (sorted[h_ceil] - sorted[h_floor]);
}

// An I/O is sequential only if its offset exactly matches the end of the
// previous I/O of the same type. No gap tolerance, no minimum run length.
void WPRRecorder::AnalyzeIOPattern(DiskIOStats& stats) const {
  if (stats.byte_offsets.size() != stats.io_types.size() ||
      stats.io_sizes.size() != stats.io_types.size()) {
    return;
  }

  size_t total_ios = stats.byte_offsets.size();

  double prev_offset = -1.0;
  double prev_size = 0.0;
  std::string prev_io_type = "";
  size_t sequential_ios = 0;

  for (size_t i = 0; i < total_ios; ++i) {
    double current_offset = stats.byte_offsets[i];
    std::string current_type = stats.io_types[i];

    // The first I/O, or the first after a type change, has no predecessor.
    if (prev_offset >= 0.0 && current_type == prev_io_type &&
        current_offset == prev_offset + prev_size) {
      sequential_ios++;
    }

    prev_offset = stats.byte_offsets[i];
    prev_size = stats.io_sizes[i];
    prev_io_type = current_type;
  }

  stats.strict_sequential_ios = sequential_ios;
  if (total_ios > 0) {
    stats.sequentiality_ratio = static_cast<double>(sequential_ios) / total_ios;
  }
}

// Weighted read-fraction classification following SPEC SFS 2014 / TPC-C.
void WPRRecorder::ClassifyIOWorkload(DiskIOStats& stats) const {
  double total_bytes = stats.read_bytes + stats.write_bytes;
  double total_operations = stats.read_operations + stats.write_operations;
  double total_time = stats.read_time_ms + stats.write_time_ms;
  
  if (stats.write_bytes > 0) {
    stats.read_write_ratio = stats.read_bytes / stats.write_bytes;
  }
  if (stats.write_operations > 0) {
    stats.read_operation_ratio = stats.read_operations / stats.write_operations;
  }
  if (stats.write_time_ms > 0) {
    stats.read_time_ratio = stats.read_time_ms / stats.write_time_ms;
  }
  
  double read_byte_score = (total_bytes > 0) ? (stats.read_bytes / total_bytes) : 0.5;
  double read_op_score = (total_operations > 0) ? (stats.read_operations / total_operations) : 0.5;
  double read_time_score = (total_time > 0) ? (stats.read_time_ms / total_time) : 0.5;
  
  double overall_read_score = (read_byte_score + read_op_score + read_time_score) / 3.0;
  
  // Convert the configured read/write ratios to read-fraction thresholds.
  // read_heavy_ratio (e.g. 3.0 = 3:1 read/write) maps to 3.0/(3.0+1) = 0.75,
  // and write_heavy_ratio (e.g. 0.33 = 1:3 read/write) maps to 0.33/(0.33+1).
  double read_heavy_threshold = metrics_config_.read_heavy_ratio / (metrics_config_.read_heavy_ratio + 1.0);
  double write_heavy_threshold = metrics_config_.write_heavy_ratio / (metrics_config_.write_heavy_ratio + 1.0);
  
  if (overall_read_score >= read_heavy_threshold) {
    stats.io_workload_type = "read_heavy";
  } else if (overall_read_score <= write_heavy_threshold) {
    stats.io_workload_type = "write_heavy";
  } else if (std::abs(overall_read_score - 0.5) <= metrics_config_.balanced_tolerance) {
    stats.io_workload_type = "balanced";
  } else {
    stats.io_workload_type = "mixed";
  }
}

std::string WPRRecorder::FindStageForIO(
    double start_time_us,
    const std::map<std::string, std::pair<uint64_t, uint64_t>>& stage_timestamps) const {
  for (const auto& [stage_name, times] : stage_timestamps) {
    uint64_t stage_start_us = times.first;
    uint64_t stage_end_us = times.second;

    if (stage_start_us == 0 || stage_end_us == 0 || stage_start_us >= stage_end_us) {
      continue;
    }

    if (start_time_us >= stage_start_us && start_time_us < stage_end_us) {
      return stage_name;
    }
  }
  return "";
}

void WPRRecorder::CalculateThroughput(DiskIOStats& stats) const {
  if (stats.start_times.empty() || stats.end_times.empty()) {
    return;
  }

  double elapsed_time_ms = stats.end_times.back() - stats.start_times.front();
  double read_time_sec = stats.read_time_ms / 1000.0;
  double write_time_sec = stats.write_time_ms / 1000.0;
  double total_io_time_sec = read_time_sec + write_time_sec;

  if (elapsed_time_ms > 0) {
    double elapsed_time_sec = elapsed_time_ms / 1000.0;
    stats.wall_clock_read_throughput = stats.read_bytes / elapsed_time_sec;
    stats.wall_clock_write_throughput = stats.write_bytes / elapsed_time_sec;
    stats.wall_clock_total_iops = (stats.read_operations + stats.write_operations) / elapsed_time_sec;
    stats.wall_clock_read_iops = stats.read_operations / elapsed_time_sec;
    stats.wall_clock_write_iops = stats.write_operations / elapsed_time_sec;
  }

  if (read_time_sec > 0) {
    stats.effective_read_throughput = stats.read_bytes / read_time_sec;
    stats.effective_read_iops = stats.read_operations / read_time_sec;
  }

  if (write_time_sec > 0) {
    stats.effective_write_throughput = stats.write_bytes / write_time_sec;
    stats.effective_write_iops = stats.write_operations / write_time_sec;
  }

  if (total_io_time_sec > 0) {
    stats.effective_total_iops = (stats.read_operations + stats.write_operations) / total_io_time_sec;
  }

  if (elapsed_time_ms > 0 && total_io_time_sec > 0) {
    double elapsed_time_sec = elapsed_time_ms / 1000.0;
    stats.io_utilization = total_io_time_sec / elapsed_time_sec;
  }
}

std::string WPRRecorder::GetIOPattern(const DiskIOStats& stats) const {
  double seq_heavy = metrics_config_.sequential_heavy_threshold;
  double rand_heavy = metrics_config_.random_heavy_threshold;

  double seq_ratio = stats.sequentiality_ratio;

  if (seq_ratio >= seq_heavy) {
    return "sequential";
  } else if (seq_ratio <= rand_heavy) {
    return "random";
  } else {
    return "mixed";
  }
}

std::map<std::string, WPRRecorder::DiskIOStats>
WPRRecorder::ExtractStageWiseDiskIOStatsFromCSV(
    const std::string& csv_file,
    const std::map<std::string, std::pair<uint64_t, uint64_t>>& stage_timestamps,
    uint64_t wpr_start_time_us,
    const std::vector<std::string>& stage_order) {

  std::filesystem::path original_path(csv_file);
  std::string assignment_log = (original_path.parent_path() /
                                (original_path.stem().string() + "_io_assignment.log")).string();
  std::ofstream assignment_file(assignment_log);
  if (!assignment_file.is_open()) {
    LogWarning("Failed to create I/O assignment log: " + assignment_log);
  } else {
    assignment_file << "I/O Assignment Log (CSV: " << csv_file
                    << ", WPR start us: " << wpr_start_time_us << ")" << std::endl;
    assignment_file << "Stage boundaries (ms):" << std::endl;
  }

  bool has_invalid_bounds = false;

  for (const auto& stage_name : stage_order) {
    auto it = stage_timestamps.find(stage_name);
    if (it == stage_timestamps.end()) {
      continue;
    }
    const auto& times = it->second;
    bool has_invalid = (times.first == 0 || times.first >= times.second);

    if (has_invalid) {
      has_invalid_bounds = true;
      if (assignment_file.is_open()) {
        assignment_file << "  " << stage_name << ": [" << times.first << ", " << times.second << ") - INVALID!" << std::endl;
      }
    } else {
      if (assignment_file.is_open()) {
        double stage_start_ms = times.first / 1000.0;
        double stage_end_ms = times.second / 1000.0;
        double duration_ms = (times.second - times.first) / 1000.0;
        assignment_file << "  " << stage_name << ": [" << std::fixed << std::setprecision(3) << stage_start_ms << ", "
                       << std::fixed << std::setprecision(3) << stage_end_ms << ") ms"
                       << " (duration: " << std::fixed << std::setprecision(3) << duration_ms << " ms)" << std::endl;
      }
    }
  }

  if (has_invalid_bounds) {
    LogWarning("Some stages have invalid timestamp boundaries!");
  }
  if (stage_timestamps.empty()) {
    LogError("No stage timestamps provided!");
    std::map<std::string, DiskIOStats> stage_stats;
    return stage_stats;
  }

  std::map<std::string, DiskIOStats> stage_stats;

  for (const auto& [stage_name, times] : stage_timestamps) {
    stage_stats[stage_name] = DiskIOStats();
  }

  std::string filtered_csv = (original_path.parent_path() /
                              (original_path.stem().string() + "_filtered" + original_path.extension().string())).string();

  int kept_rows = 0;
  if (!CreateFilteredCSV(csv_file, filtered_csv, &kept_rows)) {
    // Never fall back to the unfiltered CSV: that would analyze every process
    // on the system and produce misleading metrics.
    LogError("Failed to create filtered CSV: " + csv_file);
    return stage_stats;
  }

  if (kept_rows == 0) {
    LogWarning("No MLPerf process I/Os found; nothing to analyze.");
    return stage_stats;
  }

  std::ifstream file(filtered_csv);
  if (!file.is_open()) {
    LogError("Failed to open CSV file: " + filtered_csv);
    return stage_stats;
  }

  std::string line;
  // Per-stage I/O counter used only for the assignment-log "I/O #" label.
  // Reset whenever the assigned stage changes so numbering restarts per stage.
  std::string last_assigned_stage;
  int stage_assigned_ios = 0;

  bool header_found = false;
  while (std::getline(file, line)) {
    if (IsCsvHeaderRow(line)) {
      header_found = true;
      break;
    }
  }

  if (!header_found) {
    LogError("Column header row not found in CSV: " + filtered_csv);
    return stage_stats;
  }

  while (std::getline(file, line)) {
    line.erase(0, line.find_first_not_of(" \t\r\n"));
    line.erase(line.find_last_not_of(" \t\r\n") + 1);

    if (line.empty()) continue;

    std::vector<std::string> tokens;
    std::stringstream ss(line);
    std::string token;

    while (std::getline(ss, token, ',')) {
      token.erase(0, token.find_first_not_of(" \t\r\n"));
      token.erase(token.find_last_not_of(" \t\r\n") + 1);
      tokens.push_back(token);
    }

    // Expected columns (0-indexed):
    // 0: IO Type, 1: Start Time (us), 2: End Time (us), 3: IO Time (us),
    // 4: Disk SrvT (us), 5: IO Size (bytes), 6: Byte Offset, 7: Pri,
    // 8: QD/I, 9: QD/C, 10: IBCB, 11: IBCA, 12: IACB,
    // 13: Process Name (PID), 14: Disk, 15: Filename

    if (tokens.size() >= kMinCsvColumns) {
      double start_time_us = 0.0;
      double csv_relative_time_us = 0.0;
      double io_size = 0.0;
      double io_time_us = 0.0;
      double byte_offset = 0.0;
      
      try {
        csv_relative_time_us = std::stod(tokens[1]);
        io_time_us = std::stod(tokens[3]);
        io_size = std::stod(tokens[5]);
        byte_offset = std::stod(tokens[6]);

        // CSV timestamps are relative to the WPR start, so rebase them.
        start_time_us = csv_relative_time_us + wpr_start_time_us;
      } catch (...) {
        continue;
      }
      
      double start_time_ms = start_time_us / 1000.0;
      double io_time_ms = io_time_us / 1000.0;

      std::string io_type = tokens[0];
      std::string lower_type = io_type;
      std::transform(lower_type.begin(), lower_type.end(), lower_type.begin(), ::tolower);

      bool is_read = (lower_type.find("read") != std::string::npos);
      bool is_write = (lower_type.find("write") != std::string::npos);

      // Attribution uses the start time only.
      std::string stage_name = FindStageForIO(start_time_us, stage_timestamps);

      if (!stage_name.empty()) {
        if (stage_name != last_assigned_stage) {
          last_assigned_stage = stage_name;
          stage_assigned_ios = 0;
        }
        stage_assigned_ios++;

        if (assignment_file.is_open()) {
          const auto& stage_bounds = stage_timestamps.at(stage_name);
          double abs_time_ms = start_time_us / 1000.0;
          double time_in_stage_ms = (start_time_us - stage_bounds.first) / 1000.0;
          assignment_file << "I/O #" << stage_assigned_ios
                          << " [" << stage_name << "]"
                          << " t=" << std::fixed << std::setprecision(3) << abs_time_ms << "ms"
                          << " in_stage=" << std::fixed << std::setprecision(3) << time_in_stage_ms << "ms"
                          << " csv_t=" << std::fixed << std::setprecision(3) << (csv_relative_time_us / 1000.0) << "ms"
                          << " " << io_type
                          << " " << static_cast<long long>(io_size) << "B" << std::endl;
        }

        auto& stats = stage_stats[stage_name];

        // Pushed for every I/O, not just read/write, so io_types stays in sync
        // with the parallel vectors; a length mismatch makes AnalyzeIOPattern
        // bail out and report 0% sequentiality.
        stats.io_types.push_back(io_type);

        if (is_read) {
          stats.read_bytes += io_size;
          stats.read_operations += 1.0;
          stats.read_time_ms += io_time_ms;
          stats.read_times.push_back(io_time_ms);
        } else if (is_write) {
          stats.write_bytes += io_size;
          stats.write_operations += 1.0;
          stats.write_time_ms += io_time_ms;
          stats.write_times.push_back(io_time_ms);
        }

        stats.start_times.push_back(start_time_ms);
        stats.end_times.push_back(start_time_ms + io_time_ms);
        stats.byte_offsets.push_back(byte_offset);
        stats.io_sizes.push_back(io_size);

        if (io_size < metrics_config_.small_io_max_size) {
          stats.small_ios++;
        } else if (io_size <= metrics_config_.medium_io_max_size) {
          stats.medium_ios++;
        } else {
          stats.large_ios++;
        }
      }
    }
  }
  file.close();
  
  for (auto& [stage_name, stats] : stage_stats) {
    if (!stats.read_times.empty()) {
      stats.read_latency_p50 = CalculatePercentile(stats.read_times, 0.50);
      stats.read_latency_p90 = CalculatePercentile(stats.read_times, 0.90);
      stats.read_latency_p95 = CalculatePercentile(stats.read_times, 0.95);
      stats.read_latency_p99 = CalculatePercentile(stats.read_times, 0.99);
    }
    
    if (!stats.write_times.empty()) {
      stats.write_latency_p50 = CalculatePercentile(stats.write_times, 0.50);
      stats.write_latency_p90 = CalculatePercentile(stats.write_times, 0.90);
      stats.write_latency_p95 = CalculatePercentile(stats.write_times, 0.95);
      stats.write_latency_p99 = CalculatePercentile(stats.write_times, 0.99);
    }
    CalculateThroughput(stats);
    AnalyzeIOPattern(stats);
    ClassifyIOWorkload(stats);
  }

  if (assignment_file.is_open()) {
    assignment_file.close();
  }

  return stage_stats;
}

void WPRRecorder::PrintStageWiseStats(
    const std::map<std::string, DiskIOStats>& stage_stats,
    const std::vector<std::string>& stage_order,
    const std::map<std::string, std::pair<uint64_t, uint64_t>>& stage_timestamps) const {

  // Built in one stream and emitted with a single log call so the report is
  // not interleaved with progress output from another thread.
  std::ostringstream oss;

  oss << "\n========================================\n";
  oss << "Stage-wise I/O Statistics Report\n";
  oss << "========================================\n";

  for (const auto& stage_name : stage_order) {
    auto it = stage_stats.find(stage_name);
    if (it == stage_stats.end()) {
      continue;
    }
    const auto& stats = it->second;

    oss << "\n----------------------------------------\n";
    oss << "Stage: " << stage_name << "\n";
    oss << "----------------------------------------\n";

    auto timestamp_it = stage_timestamps.find(stage_name);
    if (timestamp_it != stage_timestamps.end()) {
      const auto& times = timestamp_it->second;
      bool has_valid_times = (times.first > 0 && times.first < times.second);
      if (has_valid_times) {
        double duration_ms = (times.second - times.first) / 1000.0;

        oss << "  Duration: " << std::fixed << std::setprecision(3)
            << duration_ms << " ms\n";
        oss << "\n";
      }
    }

    if (stats.read_operations == 0 && stats.write_operations == 0) {
      oss << "  No I/O operations recorded for this stage\n";
      continue;
    }

    oss << "I/O Operations:\n";
    oss << "  Read Operations:  " << std::llround(stats.read_operations) << "\n";
    oss << "  Write Operations: " << std::llround(stats.write_operations) << "\n";
    oss << "  Total Operations: "
        << std::llround(stats.read_operations + stats.write_operations) << "\n";

    oss << "\nData Volume:\n";
    oss << "  Read Bytes:  " << FormatBytes(stats.read_bytes) << "\n";
    oss << "  Write Bytes: " << FormatBytes(stats.write_bytes) << "\n";
    oss << "  Total Bytes: " << FormatBytes(stats.read_bytes + stats.write_bytes) << "\n";

    oss << "\nThroughput (Wall Clock):\n";
    oss << "  Read Throughput:  " << FormatBytes(stats.wall_clock_read_throughput) << "/s\n";
    oss << "  Write Throughput: " << FormatBytes(stats.wall_clock_write_throughput) << "/s\n";
    oss << "  Total Throughput: " << FormatBytes(stats.wall_clock_read_throughput + stats.wall_clock_write_throughput) << "/s\n";

    oss << "\nIOPS (Wall Clock):\n";
    oss << "  Read IOPS:  " << std::fixed << std::setprecision(2) << stats.wall_clock_read_iops << "\n";
    oss << "  Write IOPS: " << std::fixed << std::setprecision(2) << stats.wall_clock_write_iops << "\n";
    oss << "  Total IOPS: " << std::fixed << std::setprecision(2) << stats.wall_clock_total_iops << "\n";

    oss << "\nLatency (Percentiles):\n";
    oss << "  Read P50:  " << std::fixed << std::setprecision(3) << stats.read_latency_p50 << " ms\n";
    oss << "  Read P90:  " << std::fixed << std::setprecision(3) << stats.read_latency_p90 << " ms\n";
    oss << "  Read P95:  " << std::fixed << std::setprecision(3) << stats.read_latency_p95 << " ms\n";
    oss << "  Read P99:  " << std::fixed << std::setprecision(3) << stats.read_latency_p99 << " ms\n";
    oss << "  Write P50: " << std::fixed << std::setprecision(3) << stats.write_latency_p50 << " ms\n";
    oss << "  Write P90: " << std::fixed << std::setprecision(3) << stats.write_latency_p90 << " ms\n";
    oss << "  Write P95: " << std::fixed << std::setprecision(3) << stats.write_latency_p95 << " ms\n";
    oss << "  Write P99: " << std::fixed << std::setprecision(3) << stats.write_latency_p99 << " ms\n";

    oss << "\nI/O Pattern Analysis:\n";
    oss << "  Pattern: " << GetIOPattern(stats) << "\n";
    oss << "  Workload: " << stats.io_workload_type << "\n";
    oss << "  Sequentiality: " << std::fixed << std::setprecision(3) << (stats.sequentiality_ratio * 100) << "%\n";

    oss << "\nI/O Size Distribution:\n";
    oss << "  Small I/Os (<4KB):  " << stats.small_ios << "\n";
    oss << "  Medium I/Os (4-64KB): " << stats.medium_ios << "\n";
    oss << "  Large I/Os (>64KB):  " << stats.large_ios << "\n";
  }

  LOG4CXX_INFO(GetLogger(), oss.str());
}

bool WPRRecorder::SaveStageWiseStatsToJSON(
    const std::map<std::string, DiskIOStats>& stage_stats,
    const std::string& output_file) {
  
  try {
    // Same envelope as BenchmarkRunner::WriteWPRFailureMarker(), which writes
    // to this same file name, so a reader can tell the two apart.
    nlohmann::json root;
    root["capture_ok"] = true;
    root["stages"] = nlohmann::json::object();

    for (const auto& [stage_name, stats] : stage_stats) {
      nlohmann::json stage_json;
      
      stage_json["read_bytes"] = stats.read_bytes;
      stage_json["write_bytes"] = stats.write_bytes;
      stage_json["read_operations"] = stats.read_operations;
      stage_json["write_operations"] = stats.write_operations;
      stage_json["read_time_ms"] = stats.read_time_ms;
      stage_json["write_time_ms"] = stats.write_time_ms;
      
      stage_json["read_latency_p50_ms"] = stats.read_latency_p50;
      stage_json["read_latency_p90_ms"] = stats.read_latency_p90;
      stage_json["read_latency_p95_ms"] = stats.read_latency_p95;
      stage_json["read_latency_p99_ms"] = stats.read_latency_p99;
      stage_json["write_latency_p50_ms"] = stats.write_latency_p50;
      stage_json["write_latency_p90_ms"] = stats.write_latency_p90;
      stage_json["write_latency_p95_ms"] = stats.write_latency_p95;
      stage_json["write_latency_p99_ms"] = stats.write_latency_p99;
      
      stage_json["wall_clock_read_throughput"] = stats.wall_clock_read_throughput;
      stage_json["wall_clock_write_throughput"] = stats.wall_clock_write_throughput;
      stage_json["wall_clock_total_iops"] = stats.wall_clock_total_iops;
      stage_json["wall_clock_read_iops"] = stats.wall_clock_read_iops;
      stage_json["wall_clock_write_iops"] = stats.wall_clock_write_iops;
      
      stage_json["effective_read_throughput"] = stats.effective_read_throughput;
      stage_json["effective_write_throughput"] = stats.effective_write_throughput;
      stage_json["effective_total_iops"] = stats.effective_total_iops;
      stage_json["effective_read_iops"] = stats.effective_read_iops;
      stage_json["effective_write_iops"] = stats.effective_write_iops;
      
      stage_json["io_utilization"] = stats.io_utilization;
      stage_json["io_pattern"] = GetIOPattern(stats);
      stage_json["io_workload_type"] = stats.io_workload_type;
      stage_json["sequentiality_ratio"] = stats.sequentiality_ratio;
      stage_json["strict_sequential_ios"] = stats.strict_sequential_ios;

      root["stages"][stage_name] = stage_json;
    }
    
    // Strip any extension so "file.json" yields "file_stage_wise.json".
    std::filesystem::path json_base(output_file);
    json_base.replace_extension();
    std::string json_file = json_base.string() + "_stage_wise.json";
    std::ofstream out(json_file);
    if (!out.is_open()) {
      LogError("Failed to open JSON file for writing: " + json_file);
      return false;
    }
    
    out << root.dump(2);
    out.close();
    return true;
    
  } catch (const std::exception& e) {
    LogError("Error saving stage-wise stats to JSON: " + std::string(e.what()));
    return false;
  }
}

}  // namespace cil
#endif
