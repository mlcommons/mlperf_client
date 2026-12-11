#pragma once

#include <string>
#include <algorithm>
#include <regex>

namespace cil {

/**
 * @brief Configuration structure for SSD/Storage metrics calculations
 *
 * This structure contains all configurable parameters for storage metrics
 * analysis, allowing users to customize thresholds, window sizes, and
 * classification criteria without modifying the core code.
 *
 * Default values are set to industry standards for SSD performance analysis.
 */
struct StorageMetricsConfig {
  // ========================================================================
  // I/O PATTERN ANALYSIS CONFIGURATION
  // ========================================================================
  
  /**
   * @brief Block size for sequential detection (bytes)
   * 
   * The fundamental block size used to determine if I/Os are sequential.
   * SSDs typically use 4KB (4096 bytes) as the base block size.
   * 
   * Industry Standard: 4096 bytes (4KB) for SSDs
   * Recommended Values:
   *   - 4096 (4KB) - Standard SSD block size
   *   - 512 - Legacy HDD sector size
   *   - 8192 (8KB) - Some enterprise SSDs
   */
  size_t block_size = 4096;
  
  // ========================================================================
  // I/O SIZE DISTRIBUTION CONFIGURATION
  // ========================================================================
  
  /**
   * @brief Maximum size for small I/O classification (bytes)
   * 
   * I/Os smaller than this threshold are classified as "small I/Os".
   * Small I/Os typically indicate metadata operations, random access,
   * or inefficient access patterns.
   * 
   * Industry Standard: 4096 bytes (4KB) - one SSD block
   * Recommended Range: 2048 - 8192 bytes
   */
  size_t small_io_max_size = 4096;
  
  /**
   * @brief Maximum size for medium I/O classification (bytes)
   * 
   * I/Os between small_io_max_size and this threshold are classified as
   * "medium I/Os". I/Os larger than this are "large I/Os".
   * 
   * Industry Standard: 65536 bytes (64KB)
   * Recommended Range: 32768 - 131072 bytes (32KB - 128KB)
   */
  size_t medium_io_max_size = 65536;
  
  // ========================================================================
  // WORKLOAD CLASSIFICATION CONFIGURATION
  // ========================================================================
  
  /**
   * @brief Read-heavy threshold ratio
   * 
   * Minimum read-to-write ratio to classify workload as "read_heavy".
   * Based on SPEC SFS (Standard Performance Evaluation Corporation
   * Storage File Server) methodology.
   * 
   * Industry Standard: 3.0 (3:1 read/write ratio)
   * Recommended Range: 2.0 - 5.0
   * 
   * Example: With read_heavy_ratio=3.0, workloads with 3x more reads
   *          than writes are classified as read_heavy
   */
  double read_heavy_ratio = 3.0;
  
  /**
   * @brief Write-heavy threshold ratio
   * 
   * Maximum read-to-write ratio to classify workload as "write_heavy".
   * Inverse of write_heavy classification (1/write_heavy_ratio).
   * 
   * Industry Standard: 0.33 (1:3 read/write ratio)
   * Recommended Range: 0.2 - 0.5
   * 
   * Example: With write_heavy_ratio=0.33, workloads with 3x more writes
   *          than reads are classified as write_heavy
   */
  double write_heavy_ratio = 0.33;
  
  /**
   * @brief Tolerance for balanced workload classification
   * 
   * Deviation from 0.5 (50% reads, 50% writes) allowed for "balanced"
   * classification. Workloads within this tolerance are considered balanced.
   * 
   * Industry Standard: 0.2 (±20% from 50%)
   * Recommended Range: 0.1 - 0.3
   * 
   * Example: With balanced_tolerance=0.2, workloads with 40-60% reads
   *          are classified as balanced
   */
  double balanced_tolerance = 0.2;
  
  // ========================================================================
  // SEQUENTIALITY CLASSIFICATION CONFIGURATION
  // ========================================================================
  
  /**
   * @brief Sequential-heavy workload threshold (ratio)
   * 
   * Minimum sequentiality ratio to classify workload as "sequential-heavy".
   * 
   * Industry Standard: 0.7 (70% sequential)
   * Recommended Range: 0.6 - 0.8
   */
  double sequential_heavy_threshold = 0.7;
  
  /**
   * @brief Random-heavy workload threshold (ratio)
   * 
   * Maximum sequentiality ratio to classify workload as "random-heavy".
   * 
   * Industry Standard: 0.3 (30% sequential, 70% random)
   * Recommended Range: 0.2 - 0.4
   */
  double random_heavy_threshold = 0.3;
  
  // ========================================================================
  // PROCESS FILTERING WITH REGEX PATTERNS
  // ========================================================================

  /**
   * @brief Enable process filtering (only MLPerf-related processes)
   *
   * When enabled, only I/O from processes matching the include patterns will be analyzed.
   * When disabled, all I/O from all processes will be analyzed.
   */
  bool enable_process_filtering = true;

  /**
   * @brief Include process patterns with wildcard support
   *
   * Patterns use * wildcard (glob-style):
   * - "*mlperf*"            - Match any process containing "mlperf"
   * - "*mlperf*windows*.exe" - Match Windows MLPerf executables
   * - "*mlperf*mac*"        - Match macOS MLPerf processes
   * - "*mlperf*linux*"      - Match Linux MLPerf processes
   *
   * Matching is case-insensitive.
   */
  std::vector<std::string> include_process_patterns = {
      "*mlperf*",                    // Catch-all pattern for any process with "mlperf"
      "*mlperf*windows*.exe",         // Windows-specific pattern
      "*mlperf*mac*",                // macOS-specific pattern
      "*mlperf*linux*",              // Linux-specific pattern
  };

  /**
   * @brief Check if process name matches any include pattern (supports * wildcards)
   *
   * Performs case-insensitive pattern matching with glob-style wildcards.
   * Converts wildcard patterns to regex for flexible matching.
   *
   * Examples:
   * - "*mlperf*" matches "mlperf-windows.exe", "test-mlperf-client.exe"
   * - "*mlperf*windows*.exe" matches "mlperf-windows.exe", "test-mlperf-windows-latest.exe"
   *
   * @param process_name Process name to check
   * @return true if process matches any pattern, false otherwise
   */
  inline bool MatchesProcessPattern(const std::string& process_name) const {
    if (!enable_process_filtering) {
      return true;  // If disabled, include all processes
    }

    // Convert process name to lowercase for case-insensitive matching
    std::string process_lower = process_name;
    std::transform(process_lower.begin(), process_lower.end(), process_lower.begin(), ::tolower);

    // Check each pattern
    bool matched = false;
    for (const auto& pattern : include_process_patterns) {
      std::string pattern_lower = pattern;
      std::transform(pattern_lower.begin(), pattern_lower.end(), pattern_lower.begin(), ::tolower);

      // Convert wildcard pattern to regex
      // Replace * -> .*
      std::string regex_pattern = "^" + pattern_lower;
      size_t pos = 0;
      while ((pos = regex_pattern.find('*', pos)) != std::string::npos) {
        regex_pattern.replace(pos, 1, ".*");
        pos += 2;
      }
      regex_pattern += "$";

      try {
        std::regex re(regex_pattern, std::regex_constants::icase);
        if (std::regex_search(process_lower, re)) {
          matched = true;
          break;
        }
      } catch (...) {
        // Invalid regex, fallback to substring match
        std::string simple_pattern = pattern_lower;
        simple_pattern.erase(std::remove(simple_pattern.begin(), simple_pattern.end(), '*'), simple_pattern.end());
        if (!simple_pattern.empty() && process_lower.find(simple_pattern) != std::string::npos) {
          matched = true;
          break;
        }
      }
    }

    // Guaranteed fallback: match if process name contains "mlperf" anywhere
    // This ensures MLPerf processes are always caught even if pattern matching fails
    if (!matched && process_lower.find("mlperf") != std::string::npos) {
      matched = true;
    }

    return matched;
  }
};

}  // namespace cil
