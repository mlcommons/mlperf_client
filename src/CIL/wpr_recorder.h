#ifdef _WIN32
#pragma once
#include <string>
#include <map>
#include <vector>
#include <fstream>
#include <cstdint>
#include <utility>
#include <filesystem>
#include <log4cxx/logger.h>
#include "storage_metrics_config.h"

namespace cil {

/**
 * @brief Windows Performance Recorder wrapper for collecting diskio and fileio stats
 * 
 * This class provides a clean interface to WPR functionality, allowing
 * start/stop of recording and retrieval of collected statistics.
 */
class WPRRecorder {
 public:
  // The only profile used for WPR recording. Captures disk I/O metrics and
  // supports post-processing (stage-wise statistics generation).
  static const std::string kProfileDiskIO;

  struct DiskIOStats {
    // Basic Aggregates
    double read_bytes = 0.0;
    double write_bytes = 0.0;
    double read_operations = 0.0;
    double write_operations = 0.0;
    double read_time_ms = 0.0;
    double write_time_ms = 0.0;
    
    // Individual Values for Statistical Analysis
    std::vector<double> read_times;      // Individual read latencies (ms)
    std::vector<double> write_times;     // Individual write latencies (ms)
    std::vector<double> byte_offsets;    // Byte offsets for sequential analysis
    std::vector<double> io_sizes;        // I/O sizes (bytes), parallel to byte_offsets/io_types
    std::vector<double> start_times;     // I/O start times (ms)
    std::vector<double> end_times;       // I/O end times (ms)
    std::vector<std::string> io_types;   // "read" or "write" classification
    
    // Calculated Percentiles
    double read_latency_p50 = 0.0;
    double read_latency_p90 = 0.0;
    double read_latency_p95 = 0.0;
    double read_latency_p99 = 0.0;
    double write_latency_p50 = 0.0;
    double write_latency_p90 = 0.0;
    double write_latency_p95 = 0.0;
    double write_latency_p99 = 0.0;
    
    // I/O Pattern Analysis
    double sequentiality_ratio = 0.0;  // 0.0 = all random, 1.0 = all sequential

    // Strict I/O Pattern Analysis (exact offset continuity, no gap tolerance)
    size_t strict_sequential_ios = 0;
    
    // I/O Size Distribution
    size_t small_ios = 0;      // I/Os < 4KB
    size_t medium_ios = 0;     // I/Os 4KB - 64KB
    size_t large_ios = 0;      // I/Os > 64KB
    
    // Throughput & IOPS
    // Wall clock based throughput (includes idle time)
    double wall_clock_read_throughput = 0.0;      // bytes/sec (elapsed time)
    double wall_clock_write_throughput = 0.0;     // bytes/sec (elapsed time)
    double wall_clock_total_iops = 0.0;           // operations/sec (elapsed time)
    double wall_clock_read_iops = 0.0;            // read operations/sec (elapsed time)
    double wall_clock_write_iops = 0.0;           // write operations/sec (elapsed time)

    // Effective throughput (I/O busy time only)
    double effective_read_throughput = 0.0;       // bytes/sec (actual I/O time)
    double effective_write_throughput = 0.0;      // bytes/sec (actual I/O time)
    double effective_total_iops = 0.0;           // operations/sec (actual I/O time)
    double effective_read_iops = 0.0;            // read operations/sec (actual I/O time)
    double effective_write_iops = 0.0;           // write operations/sec (actual I/O time)

    // I/O utilization (ratio of I/O time to elapsed time)
    double io_utilization = 0.0;                  // 0.0 to 1.0 (0% to 100%)
    
    // Read/Write Classification
    std::string io_workload_type = "mixed";  // "read_heavy", "write_heavy", "mixed", "balanced"
    double read_write_ratio = 0.0;           // read_bytes / write_bytes
    double read_operation_ratio = 0.0;      // read_operations / write_operations
    double read_time_ratio = 0.0;            // read_time_ms / write_time_ms
  };


  WPRRecorder();
  ~WPRRecorder();

  // Prevent copying
  WPRRecorder(const WPRRecorder&) = delete;
  WPRRecorder& operator=(const WPRRecorder&) = delete;

  /**
   * @brief Initialize WPR recorder
   * @return true if initialization successful
   */
  bool Initialize();

  /**
   * @brief Start WPR recording with specified profile
   * @param profile Profile name (e.g., "DiskIO.FileIO")
   * @param output_file Optional output file path for ETL trace
   * @return true if recording started successfully
   */
  bool StartRecording(const std::string& profile = kProfileDiskIO,
                       const std::string& output_file = "");

  /**
   * @brief Stop WPR recording
   * @return true if recording stopped successfully
   */
  bool StopRecording();

  /**
   * @brief Cancel any active WPR session without writing a trace file.
   *
   * Used by Initialize() to clear a session left over from a previous run, and
   * by the runner when `wpr -start` fails.
   *
   * @return true if the session was cancelled.
   */
  bool CancelRecording();

  /**
   * @brief Get the full path of the last ETL output file created
   * @return The full path (output directory + filename) of the last ETL file
   */
  std::string GetLastOutputFile() const {
    return (std::filesystem::path(output_directory_) / current_output_filename_).string();
  }

  /**
   * @brief Check if recording is currently active
   * @return true if recording is in progress
   */
  bool IsRecording() const {
    return is_recording_;
  }

  /**
   * @brief Set the output directory for ETL files
   * @param directory Path to the output directory
   */
  void SetOutputDirectory(const std::string& directory) {
    output_directory_ = directory;
  }

  /**
   * @brief Get the current output directory
   * @return Current output directory path
   */
  std::string GetOutputDirectory() const {
    return output_directory_;
  }

  /**
   * @brief Get the last error message
   * @return Error description string
   */
  std::string GetLastError() const {
    return last_error_;
  }

  // ---- NEW CODE START ----
  // Stage-wise I/O filtering APIs
  /**
   * @brief Extract stage-wise disk I/O statistics from CSV
   * @param csv_file Path to the CSV file
   * @param stage_timestamps Map of stage names to (start_time_us, end_time_us) pairs
   * @param wpr_start_time_us WPR recording start time in microseconds (for CSV timestamp alignment)
   * @param stage_order Stage names in execution order, used to validate boundaries
   * @return Map of stage names to DiskIOStats structures
   */
  std::map<std::string, DiskIOStats> ExtractStageWiseDiskIOStatsFromCSV(
      const std::string& csv_file,
      const std::map<std::string, std::pair<uint64_t, uint64_t>>& stage_timestamps,
      uint64_t wpr_start_time_us,
      const std::vector<std::string>& stage_order);
  
  /**
   * @brief Print stage-wise statistics
   * @param stage_stats Map of stage names to DiskIOStats structures
   * @param stage_order Vector of stage names in the order to print (for proper sequencing)
   * @param stage_timestamps Map of stage names to (start_time_us, end_time_us) pairs
   */
  void PrintStageWiseStats(const std::map<std::string, DiskIOStats>& stage_stats,
                           const std::vector<std::string>& stage_order,
                           const std::map<std::string, std::pair<uint64_t, uint64_t>>& stage_timestamps) const;
  
  /**
   * @brief Save stage-wise statistics to JSON file
   * @param stage_stats Map of stage names to DiskIOStats structures
   * @param output_file Base filename (without extension) for the JSON file
   * @return true if JSON file saved successfully
   */
  bool SaveStageWiseStatsToJSON(
      const std::map<std::string, DiskIOStats>& stage_stats,
      const std::string& output_file);
  // ---- NEW CODE END ----

  // ---- CONVERSION METHODS (for stage-wise processing) ----
  /**
   * @brief Convert ETL file to CSV format
   * @param etl_file Path to the ETL file (without extension)
   * @return true if conversion successful
   */
  bool ConvertETLToCSV(const std::string& etl_file);

  // ---- CONVERSION METHODS END ----

 private:
  /// Logger shared by every WPRRecorder instance. Reuses the "SystemController"
  /// logger, which is the one the runner itself logs through, so WPR messages
  /// land on the same console and log files as the rest of the run.
  static const log4cxx::LoggerPtr& GetLogger();

  void LogError(const std::string& message) const;

  /// Report a non-fatal problem through log4cxx.
  void LogWarning(const std::string& message) const;

  bool is_recording_;
  std::string last_error_;
  std::string current_output_filename_;
  std::string output_directory_;    //for output directory creation to store wpr captures
  std::string current_profile_;     // Track the current profile being used
  
  // Storage metrics configuration
  StorageMetricsConfig metrics_config_;
  
  // Internal methods
  // Returns true if the line is the CSV column-header row. xperf emits a
  // metadata preamble of variable length before the header, so consumers
  // detect the header by its content rather than assuming a fixed position.
  // The header layout is profile-specific (diskio: "IO Type"/"Start Time");
  // unknown profiles fall back to the first non-empty line.
  bool IsCsvHeaderRow(const std::string& line) const;

  // Create a filtered CSV containing only MLPerf-related process I/O rows.
  // Returns true on success (filtered file written). On failure, returns false
  // for file errors. If matched_rows_out is non-null, it receives the number of
  // rows that matched the filter (0 means filtering succeeded but no matching
  // rows were found).
  bool CreateFilteredCSV(const std::string& original_csv,
                         const std::string& filtered_csv,
                         int* matched_rows_out = nullptr);

  std::string FormatBytes(double bytes) const;
  
  // Helper methods for industry-standard calculations
  double CalculatePercentile(const std::vector<double>& values, double percentile) const;
  void AnalyzeIOPattern(DiskIOStats& stats) const;
  void ClassifyIOWorkload(DiskIOStats& stats) const;
  void CalculateThroughput(DiskIOStats& stats) const;

  // Find the stage whose [start, end) time window contains the given I/O
  // start time. Returns an empty string if no stage matches.
  std::string FindStageForIO(
      double start_time_us,
      const std::map<std::string, std::pair<uint64_t, uint64_t>>& stage_timestamps) const;


  // Modular IO pattern classification - returns simple string
  std::string GetIOPattern(const DiskIOStats& stats) const;

  // Process filtering helper
  bool ShouldIncludeProcess(const std::string& process_name) const;
};

}  // namespace cil
#endif
