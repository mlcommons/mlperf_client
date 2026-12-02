/**
 * @file gui_utils.h
 * @brief Utility functions for GUI components and helpers.
 * Provides helpers for common GUI operations, conversions, and event handling.
 */

#ifndef GUI_UTILS_H_
#define GUI_UTILS_H_

#include <QString>
#include <QStringList>

class QWidget;

namespace gui {
namespace utils {

QString GetDeviceIcon(const QString& device_type);
QString GetCPUIcon(const QString& vendor);
QString GetGPUIcon(const QString& vendor);
QString GetNPUIcon(const QString& vendor);
QString GetOSIcon(const QString& name);

double BytesToGb(size_t bytes);

QString GBToString(double gb);

double BytesToNearestGB(size_t bytes);

QString BytesToHumanReadableString(uint64_t bytes);

// Generate display name for an execution provider card.
QString EPCardName(const QString& file_name, const QString& ep_name);

// Device part of a config file name, e.g. "GPU" for "..._GPU-MTP".
QString EPCardDeviceType(const QString& file_name);

QString ModelDisplayName(const std::string& model_name);

QString NormalizeNewlines(const QString& text);

// Human-readable list of optimization ids, e.g. "Speculative decoding".
QString OptimizationsDisplayText(const QStringList& optimizations);

// Task name for a prompt file path/URL, matching the "category" the prompt
// file reports in results; unknown files fall back to their basename.
QString PromptTaskName(const std::string& input_path);

// Compact form of a PromptTaskName() result, e.g. "DA2"; unknown names pass
// through unchanged.
QString PromptTaskShortName(const QString& task_name);

// Config category pill ("base", "extended", "experimental").
QWidget* CreateCategoryBadge(const QString& category, QWidget* parent);

// Scenario kind pill ("LLM", "Agentic", "VLM", "Image gen").
QWidget* CreateScenarioKindBadge(const QString& scenario_kind, QWidget* parent,
                                 bool compact = false);

}  // namespace utils
}  // namespace gui

#endif  // GUI_UTILS_H_
