#include "gui_utils.h"

#include <QFileInfo>
#include <QHBoxLayout>
#include <QIcon>
#include <QLabel>
#include <QMap>
#include <QStringList>
#include <QWidget>

#include "../CIL/benchmark/runner.h"
#include "../CIL/execution_provider.h"
#include "../CIL/utils.h"

namespace gui {
namespace utils {
QString GetDeviceIcon(const QString& device_type) {
  if (device_type == "GPU") return ":/icons/resources/icons/bi_gpu_card.png";
  return ":/icons/resources/icons/ri_npu-line.png";
}

QString GetCPUIcon(const QString& vendor) {
  if (vendor.contains("Intel")) return ":/icons/resources/icons/intel_logo.png";
  if (vendor.contains("AMD") || vendor.contains("Advanced Micro Devices"))
    return ":/icons/resources/icons/amd_logo.png";
  if (vendor.contains("qualcomm", Qt::CaseInsensitive))
    return ":/icons/resources/icons/qualcomm_logo.png";

  return ":/icons/resources/icons/cpu.png";
}

QString GetGPUIcon(const QString& vendor) {
  if (vendor.contains("Intel")) return ":/icons/resources/icons/intel_logo.png";
  if (vendor.contains("nvidia", Qt::CaseInsensitive))
    return ":/icons/resources/icons/nvidia_logo.png";
  if (vendor.contains("AMD") || vendor.contains("Advanced Micro Devices"))
    return ":/icons/resources/icons/amd_logo.png";
  if (vendor.contains("qualcomm", Qt::CaseInsensitive))
    return ":/icons/resources/icons/qualcomm_logo.png";
  return ":/icons/resources/icons/gpu.png";
}

QString GetNPUIcon(const QString& vendor) {
  if (vendor.contains("Intel")) return ":/icons/resources/icons/intel_logo.png";
  if (vendor.contains("AMD") || vendor.contains("Advanced Micro Devices"))
    return ":/icons/resources/icons/amd_logo.png";
  if (vendor.contains("qualcomm", Qt::CaseInsensitive))
    return ":/icons/resources/icons/qualcomm_logo.png";
  return ":/icons/resources/icons/npu.png";
}

QString GetOSIcon(const QString& name) {
  if (name.contains("Windows 10"))
    return ":/icons/resources/icons/windows10.png";
  if (name.contains("Windows 11"))
    return ":/icons/resources/icons/windows11.png";
  if (name.contains("osx", Qt::CaseInsensitive))
    return ":/icons/resources/icons/macos.png";

  return ":/icons/resources/icons/os.png";
}

double BytesToGb(size_t bytes) { return cil::utils::BytesToGb(bytes); }

QString GBToString(double gb) {
  return QString::fromStdString(cil::utils::GBToString(gb));
}

double BytesToNearestGB(size_t bytes) {
  return cil::utils::BytesToNearestGB(bytes);
}

QString BytesToHumanReadableString(uint64_t bytes) {
  double kb = 1024.0;
  double mb = kb * 1024.0;
  double gb = mb * 1024.0;

  if (bytes >= gb) {
    return QString("%1 GB").arg(bytes / gb, 0, 'f', 1);
  } else if (bytes >= mb) {
    return QString("%1 MB").arg(bytes / mb, 0, 'f', 1);
  } else if (bytes >= kb) {
    return QString("%1 KB").arg(bytes / kb, 0, 'f', 0);
  }

  return QString("%1 B").arg(bytes);
}

namespace {

// Splits the parts after "Vendor_EP-Kit" into device tokens and variant
// tokens, e.g. "GPU-A2-MTP" -> {"GPU"}, {"A2", "MTP"}.
void SplitDeviceAndVariant(const QStringList& name_list, QStringList& devices,
                           QStringList& variants) {
  static const QStringList kDevices = {"CPU", "GPU", "NPU"};
  for (int i = 2; i < name_list.size(); ++i)
    for (const QString& token : name_list[i].split('-', Qt::SkipEmptyParts)) {
      if (token.compare("Default", Qt::CaseInsensitive) == 0) continue;
      (kDevices.contains(token.toUpper()) ? devices : variants) << token;
    }
}

}  // namespace

QString EPCardDeviceType(const QString& file_name) {
  QStringList devices, variants;
  SplitDeviceAndVariant(file_name.split('_'), devices, variants);
  return devices.join('-');
}

QString EPCardName(const QString& file_name, const QString& ep_name) {
  QString long_ep_name =
      QString::fromStdString(cil::EPNameToLongName(ep_name.toStdString()));
  QStringList name_list = file_name.split('_');
  if (name_list.size() < 3) return long_ep_name;
  QStringList devices, variants;
  SplitDeviceAndVariant(name_list, devices, variants);
  int kit_start_index = name_list[1].indexOf('-');
  if (kit_start_index != -1) {
    QString kit_name = name_list[1].mid(kit_start_index + 1);
    if (kit_name.compare("DML", Qt::CaseInsensitive) == 0)
      kit_name = QStringLiteral("DirectML");
    kit_name.replace("-", " ");
    // Skip kits the EP name already carries, e.g. "ORT GenAI Ryzen AI".
    if (!kit_name.isEmpty() &&
        !QString(long_ep_name)
             .remove(' ')
             .contains(QString(kit_name).remove(' '), Qt::CaseInsensitive))
      long_ep_name += " " + kit_name;
  }
  QString card_name = name_list[0] + " " + long_ep_name;
  if (!devices.isEmpty()) card_name += " " + devices.join('-');
  if (!variants.isEmpty()) card_name += " " + variants.join(' ');
  return card_name;
}

QString ModelDisplayName(const std::string& model_name) {
  auto model_display_name = cil::BenchmarkRunner::GetModelFullName(model_name);
  if (model_display_name.empty()) model_display_name = model_name;
  return QString::fromStdString(model_display_name);
}

QString NormalizeNewlines(const QString& text) {
  QString result = text;
  for (int i = 1; i < result.size(); ++i)
    if (result[i] == '\n') {
      const QChar prev = result[i - 1];
      if (prev.isPunct()) {
        result[i] = ' ';  // replace '\n' with space
      } else {
        result[i] = ' ';
        result.insert(i, '.');  // insert '.' before the space
        ++i;
      }
    }

  return result;
}

QString OptimizationsDisplayText(const QStringList& optimizations) {
  QStringList names;
  for (QString name : optimizations) {
    name.replace('-', ' ');
    if (!name.isEmpty()) name[0] = name[0].toUpper();
    names << name;
  }
  return names.join(", ");
}

QString PromptTaskName(const std::string& input_path) {
  static const QMap<QString, QString> kTaskNames = {
      {"greedy-prompt_cot.39329", "Content Generation"},
      {"greedy-prompt_niv.415874", "Content Generation"},
      {"greedy-prompt_t0.677207", "Content Generation"},
      {"greedy-prompt_flan.63349", "Creative Writing"},
      {"greedy-prompt_niv.123362", "Creative Writing"},
      {"greedy-prompt_niv.77134", "Creative Writing"},
      {"data_csv2json", "Structured Text"},
      {"events_ics2xml", "Structured Text"},
      {"benchmark_stage_cpp_2k", "Code Analysis"},
      {"command_parser_cpp_2k", "Code Analysis"},
      {"performance_counter_group_cpp_2k", "Code Analysis"},
      {"booksum_4k", "Summarization, Intermediate"},
      {"downloader_cpp_4k", "Summarization, Intermediate"},
      {"booksum_8k", "Summarization, Substantial"},
      {"gov_report_train_infrastructure", "Summarization, Substantial"},
      {"multi_seed_prompts", "Text to Image"},
      {"swe-agent-prompts", "SWE Agent"},
      {"da-agent-scenario", "Data Analyst Agent"},
      {"da2-agent-scenario", "Data Analyst 2 Agent"},
      {"dr-agent-prompts", "Deep Research Agent"},
      {"securitycam-dropoff", "Security camera drop-off watch"},
  };
  const QString base_name =
      QFileInfo(QString::fromStdString(input_path)).completeBaseName();
  return kTaskNames.value(base_name.toLower(), base_name);
}

QString PromptTaskShortName(const QString& task_name) {
  static const QMap<QString, QString> kShortNames = {
      {"Content Generation", "Content"},
      {"Creative Writing", "Creative"},
      {"Structured Text", "Structured"},
      {"Code Analysis", "Code"},
      {"Summarization, Intermediate", "Summary 4k"},
      {"Summarization, Substantial", "Summary 8k"},
      {"SWE Agent", "SWE"},
      {"Data Analyst Agent", "DA"},
      {"Data Analyst 2 Agent", "DA2"},
      {"Deep Research Agent", "DR"},
      {"Security camera drop-off watch", "SecurityCam"},
  };
  return kShortNames.value(task_name, task_name);
}

QWidget* CreateCategoryBadge(const QString& category, QWidget* parent) {
  QWidget* category_widget = new QWidget(parent);
  QLabel* category_icon = new QLabel(category_widget);
  category_icon->setPixmap(
      QIcon(QString(":/icons/resources/icons/category_%1.png").arg(category))
          .pixmap(16, 16));

  QString category_text_upper = category;
  if (!category_text_upper.isEmpty())
    category_text_upper[0] = category_text_upper[0].toUpper();
  QLabel* category_label = new QLabel(category_text_upper, category_widget);
  category_label->setProperty("class", "medium_normal_label");

  QHBoxLayout* category_layout = new QHBoxLayout;
  category_layout->setContentsMargins(10, 0, 10, 0);
  category_layout->addWidget(category_icon);
  category_layout->addWidget(category_label);
  category_widget->setProperty("class", "category_widget");
  category_widget->setProperty("category", category);
  category_widget->setLayout(category_layout);
  return category_widget;
}

QWidget* CreateScenarioKindBadge(const QString& scenario_kind, QWidget* parent,
                                 bool compact) {
  QWidget* kind_widget = new QWidget(parent);
  QLabel* kind_label = new QLabel(scenario_kind, kind_widget);
  kind_label->setProperty(
      "class", compact ? "small_normal_label" : "medium_normal_label");
  QHBoxLayout* kind_layout = new QHBoxLayout;
  const int margin = compact ? 6 : 10;
  kind_layout->setContentsMargins(margin, 0, margin, 0);
  kind_layout->addWidget(kind_label);
  kind_widget->setProperty("class", "scenario_kind_widget");
  kind_widget->setProperty("scenario_kind", scenario_kind);
  kind_widget->setProperty("compact", compact);
  kind_widget->setLayout(kind_layout);
  return kind_widget;
}

}  // namespace utils
}  // namespace gui
