#include "ep_exapandable_widget.h"

#include <QCheckBox>
#include <QLayout>
#include <QListView>
#include <QMap>
#include <QPushButton>

#include "core/gui_utils.h"
#include "elided_label.h"
#include "json_schema_pair.h"

#define NO_OF_WIDGETS_IN_ROW 2

ContentWidget::ContentWidget(const nlohmann::json &fields,
                             const nlohmann::json &values,
                             const QStringList &devices, QWidget *parent)
    : QWidget(parent) {
  SetupUi(fields, values, devices);
}

void ContentWidget::SetupUi(const nlohmann::json &fields,
                            const nlohmann::json &values,
                            const QStringList &devices) {
  main_layout_ = new QGridLayout();
  main_layout_->setContentsMargins(20, 10, 20, 10);
  main_layout_->setHorizontalSpacing(20);
  main_layout_->setVerticalSpacing(10);
  setLayout(main_layout_);
  main_layout_->setColumnStretch(1, 1);
  main_layout_->setColumnStretch(3, 1);

  original_values_ = values;
  // The schema describes possible settings, not backend defaults. In particular,
  // omitted batch sizes must remain omitted so the backend can choose them.
  nlohmann::json fields_overriden = nlohmann::json::object();
  for (const auto &[name, value] : values.items()) {
    if (fields.contains(name)) {
      fields_overriden[name] = fields[name];
      fields_overriden[name]["default"] = value;
    } else {
      nlohmann::json new_schema;
      new_schema["default"] = value;
      std::string value_type_name;
      switch (value.type()) {
        case nlohmann::json::value_t::number_integer:
        case nlohmann::json::value_t::number_unsigned:
          value_type_name = "integer";
          break;
        case nlohmann::json::value_t::number_float:
          value_type_name = "float";
          break;
        default:
          value_type_name = value.type_name();
          break;
      }
      new_schema["type"] = value_type_name;
      fields_overriden[name] = new_schema;
    }
  }

  nlohmann::json device_schema;
  device_schema["type"] = "string";
  if (devices.size() > 1) device_schema["enum"].push_back("All");
  for (const auto &device : devices)
    device_schema["enum"].push_back(device.toStdString());
  fields_overriden["Device"] = device_schema;

  int count = 0;
  for (const auto &[field_name, field_schema] : fields_overriden.items()) {
    QString field_name_str = QString::fromStdString(field_name);
    auto json_schema_pair =
        new JsonSchemaPair(field_name_str, field_schema, this);
    m_json_schema_pairs.append(json_schema_pair);
    initial_widget_values_[field_name] = json_schema_pair->GetValue();

    // Hide fields the config identity already pins (device, backend,
    // device_ep, quantization) and passthrough fields (nested object/array
    // config the harness consumes but the user can't edit) — all still
    // round-trip via m_json_schema_pairs in GetConfiguration().
    if (field_name_str == "device_type" || field_name_str == "device_id" ||
        field_name_str == "device_vendor" || field_name_str == "device_name" ||
        field_name_str == "backend" || field_name_str == "device_ep" ||
        field_name_str == "quantization" ||
        json_schema_pair->GetWidgetType() == "passthrough") {
      json_schema_pair->GetInputWidget()->hide();
      json_schema_pair->GetLabelWidget()->hide();
      continue;
    }

    int row = count / NO_OF_WIDGETS_IN_ROW;
    int col = count % NO_OF_WIDGETS_IN_ROW;
    // create a warpping widget for the input widget to able to add a spacer
    QWidget *input_widget_wrapper = new QWidget(this);
    QHBoxLayout *input_widget_wrapper_layout =
        new QHBoxLayout(input_widget_wrapper);
    input_widget_wrapper_layout->setContentsMargins(0, 0, 0, 0);
    input_widget_wrapper_layout->addWidget(json_schema_pair->GetInputWidget());
    input_widget_wrapper_layout->addStretch();
    input_widget_wrapper->setLayout(input_widget_wrapper_layout);

    main_layout_->addWidget(json_schema_pair->GetLabelWidget(), row, col * 2);
    main_layout_->addWidget(input_widget_wrapper, row, col * 2 + 1);
    count++;
  }
}

nlohmann::json ContentWidget::GetConfiguration() {
  nlohmann::json output = original_values_;
  for (auto widget : m_json_schema_pairs) {
    const auto key = widget->GetKey().toStdString();
    const auto value = widget->GetValue();
    // Preserve the original JSON unless the user changes the control. Device is
    // a GUI-only selector consumed by AppController before running the config.
    if (key == "Device" || value != initial_widget_values_.at(key))
      output[key] = value;
  }
  return output;
}

EPExpandableHeaderWidget::EPExpandableHeaderWidget(
    const QString &ep_name, const QString &short_description,
    const QString &help_text, const QString &category,
    const QString &scenario_kind, const QStringList &prompt_types,
    const QStringList &optimizations, QWidget *parent)
    : QWidget(parent) {
  SetupUi(ep_name, short_description, help_text, category, scenario_kind,
          prompt_types, optimizations);
  SetupConnections();
  SetSelected(false);
}

void EPExpandableHeaderWidget::SetDeletable(bool b) {
  m_delete_button->setEnabled(b);
}

bool EPExpandableHeaderWidget::IsSelected() const {
  return m_select_button->isChecked();
}
QString EPExpandableHeaderWidget::GetPromptsType() const {
  return m_prompts_box->currentData().toString();
}

void EPExpandableHeaderWidget::SetChecked(bool checked) const {
  m_select_button->setChecked(checked);
}

int EPExpandableHeaderWidget::GetEPNameWidthHint() const {
  m_ep_name->ensurePolished();
  const QMargins margins = m_ep_name->contentsMargins();
  return m_ep_name->fontMetrics().horizontalAdvance(m_ep_name->text()) +
         margins.left() + margins.right() + 2;
}

int EPExpandableHeaderWidget::GetEPNameWidth() const {
  return m_ep_name->width();
}

void EPExpandableHeaderWidget::SetEPNameWidth(int width) {
  m_ep_name->setFixedWidth(width);
}

void EPExpandableHeaderWidget::SetupUi(const QString &ep_name,
                                       const QString &short_description,
                                       const QString &help_text,
                                       const QString &category,
                                       const QString &scenario_kind,
                                       const QStringList &prompt_types,
                                       const QStringList &optimizations) {
  setFixedHeight(60);

  m_select_button = new QCheckBox(this);
  m_select_button->setProperty("class", "primary_checkbox");

  m_ep_name = new QLabel(ep_name, this);
  m_ep_name->setObjectName("ep_name_label");
  m_ep_name->setProperty("class", "ep_name_label");
  m_ep_name->setMinimumWidth(200);
  m_ep_name->setWordWrap(true);

  m_info_icon = new QLabel(this);
  m_info_icon->setPixmap(
      QIcon(":/icons/resources/icons/ep_info_icon.png").pixmap(16, 16));
  m_info_icon->setToolTip(help_text);

  ElidedLabel *description_label = new ElidedLabel(short_description, this);
  description_label->setObjectName("ep_short_description_label");
  m_tasks_label = new ElidedLabel(this);
  m_tasks_label->setObjectName("ep_tasks_label");
  m_tasks_label->hide();
  QVBoxLayout *description_layout = new QVBoxLayout;
  description_layout->setContentsMargins(0, 0, 0, 0);
  description_layout->setSpacing(0);
  description_layout->addWidget(description_label);
  description_layout->addWidget(m_tasks_label);

  static const QMap<QString, QString> kPromptTooltips = {
      {"base", "Run the benchmark on base prompts only."},
      {"extended", "Run the benchmark on extended (4k/8k) prompts only."},
  };
  QStringList groups = prompt_types;
  if (groups.isEmpty()) groups << QStringLiteral("base");

  m_prompts_box = new QComboBox(this);
  m_prompts_box->setView(new QListView());
  for (const QString &group : groups) {
    QString label = group;
    if (!label.isEmpty()) label[0] = label[0].toUpper();
    m_prompts_box->addItem(label, group);
    m_prompts_box->setItemData(
        m_prompts_box->count() - 1,
        kPromptTooltips.value(
            group.toLower(),
            QString("Run the benchmark on %1 prompts only.").arg(group)),
        Qt::ToolTipRole);
  }
  if (groups.size() > 1) {
    m_prompts_box->addItem("Both", QStringLiteral("both"));
    m_prompts_box->setItemData(m_prompts_box->count() - 1,
                               "Run the benchmark on all prompt groups.",
                               Qt::ToolTipRole);
  }
  m_prompts_box->setToolTip(
      m_prompts_box->itemData(0, Qt::ToolTipRole).toString());
  connect(m_prompts_box, &QComboBox::currentIndexChanged, this,
          [this](int index) {
            m_prompts_box->setToolTip(
                m_prompts_box->itemData(index, Qt::ToolTipRole).toString());
          });

  // m_prompts_box->setProperty("class", "secondary_checkbox");
  QLabel *ext_prompts_label = new QLabel("Prompts", this);
  ext_prompts_label->setObjectName("ep_short_description_label");
  QHBoxLayout *ext_prompts_layout = new QHBoxLayout();
  ext_prompts_layout->setSpacing(5);
  ext_prompts_layout->addWidget(ext_prompts_label);
  ext_prompts_layout->addWidget(m_prompts_box);
  m_prompts_widget = new QWidget(this);
  m_prompts_widget->setLayout(ext_prompts_layout);

  QWidget *category_widget = gui::utils::CreateCategoryBadge(category, this);

  QWidget *kind_widget =
      gui::utils::CreateScenarioKindBadge(scenario_kind, this);

  QLabel *optimizations_label = nullptr;
  if (!optimizations.isEmpty()) {
    optimizations_label =
        new QLabel(gui::utils::OptimizationsDisplayText(optimizations), this);
    optimizations_label->setProperty("class", "optimizations_label");
    optimizations_label->setToolTip("Optimizations: " +
                                    optimizations.join(", "));
  }

  // Add and Delete buttons
  auto createBtnFn = [this](const QString &icon_normal,
                            const QString &icon_disabled) {
    QPushButton *button = new QPushButton(this);
    button->setFixedSize(40, 40);
    button->setIconSize(QSize(24, 24));
    QIcon icon;
    icon.addPixmap(QPixmap(icon_normal), QIcon::Normal);
    icon.addPixmap(QPixmap(icon_disabled), QIcon::Disabled);
    button->setIcon(QIcon(icon));
    button->setProperty("class", "secondary_button_with_icon");
    button->setProperty("has_border", true);
    return button;
  };
  m_add_button = createBtnFn(":/icons/resources/icons/add.png",
                             ":/icons/resources/icons/add_disabled.png");
  m_delete_button = createBtnFn(":/icons/resources/icons/delete.png",
                                ":/icons/resources/icons/delete_disabled.png");

  QHBoxLayout *main_layout = new QHBoxLayout(this);
  main_layout->setContentsMargins(15, 5, 15, 5);
  main_layout->setSpacing(5);
  main_layout->addWidget(m_select_button);
  main_layout->addWidget(m_ep_name);
  main_layout->addSpacing(5);
  main_layout->addWidget(m_info_icon);
  main_layout->addLayout(description_layout, 1);
  if (optimizations_label) main_layout->addWidget(optimizations_label);
  main_layout->addWidget(kind_widget);
  main_layout->addWidget(category_widget);
  main_layout->addWidget(m_prompts_widget);
  main_layout->addWidget(m_delete_button);
  main_layout->addSpacing(5);
  main_layout->addWidget(m_add_button);
  setLayout(main_layout);
}

void EPExpandableHeaderWidget::SetupConnections() {
  connect(m_add_button, &QPushButton::clicked, this,
          &EPExpandableHeaderWidget::AddButtonClicked);
  connect(m_delete_button, &QPushButton::clicked, this,
          &EPExpandableHeaderWidget::DeleteButtonClicked);
  connect(m_select_button, &QCheckBox::toggled, this,
          &EPExpandableHeaderWidget::SetSelected);
}

void EPExpandableHeaderWidget::SetPromptGroupTasks(
    const QMap<QString, QStringList> &group_tasks) {
  if (group_tasks.isEmpty()) return;
  QStringList all_tasks, group_lines, short_group_lines;
  for (int i = 0; i < m_prompts_box->count(); ++i) {
    const QString group = m_prompts_box->itemData(i).toString();
    QStringList tasks = all_tasks;
    if (group != QStringLiteral("both")) {
      tasks = group_tasks.value(group);
      all_tasks << tasks;
      group_lines << m_prompts_box->itemText(i) + ": " + tasks.join(", ");
      QStringList short_tasks;
      for (const QString &task : tasks)
        short_tasks << gui::utils::PromptTaskShortName(task);
      short_group_lines << m_prompts_box->itemText(i) + ": " +
                               short_tasks.join(", ");
    }
    m_prompts_box->setItemData(i, "Tasks: " + tasks.join(", "),
                               Qt::ToolTipRole);
  }
  m_prompts_box->setToolTip(
      m_prompts_box->itemData(m_prompts_box->currentIndex(), Qt::ToolTipRole)
          .toString());
  m_info_icon->setToolTip(m_info_icon->toolTip() + "\n\nTasks\n" +
                          group_lines.join('\n'));
  m_tasks_label->SetText(short_group_lines.join("  ·  "));
  m_tasks_label->setToolTip(group_lines.join('\n'));
  m_tasks_label->show();
}

void EPExpandableHeaderWidget::SetSelected(bool selected) {
  m_prompts_widget->setVisible(selected && m_prompts_box->count() > 1);
  m_add_button->setVisible(selected);
  m_delete_button->setVisible(selected);
  emit SelectionChanged(selected);
}

EPExpandableWidget::EPExpandableWidget(
    const QString &ep_name, const QString &short_description,
    const QString &help_text, const QString &category,
    const QString &scenario_kind, const QStringList &prompt_types,
    const QStringList &optimizations, const QStringList &devices,
    const nlohmann::json &fields, const nlohmann::json &values,
    const QString &unsupported_reason, QWidget *parent)

    : ExpandableWidget(parent) {
  SetupUi(ep_name, short_description, help_text, category, scenario_kind,
          prompt_types, optimizations, devices, fields, values,
          unsupported_reason);
  SetupConnections();

  OnSelectionChanged(m_header_widget->IsSelected());
}

void EPExpandableWidget::SetDeletable(bool b) {
  m_header_widget->SetDeletable(b);
}

bool EPExpandableWidget::IsSelected() const {
  return m_header_widget->IsSelected();
}

QString EPExpandableWidget::GetPromptsType() const {
  return m_header_widget->GetPromptsType();
}

void EPExpandableWidget::SetPromptGroupTasks(
    const QMap<QString, QStringList> &group_tasks) {
  m_header_widget->SetPromptGroupTasks(group_tasks);
}

int EPExpandableWidget::GetEPNameWidthHint() const {
  return m_header_widget->GetEPNameWidthHint();
}

int EPExpandableWidget::GetEPNameWidth() const {
  return m_header_widget->GetEPNameWidth();
}

void EPExpandableWidget::SetEPNameWidth(int width) {
  m_header_widget->SetEPNameWidth(width);
}

void EPExpandableWidget::SetupUi(
    const QString &ep_name, const QString &short_description,
    const QString &help_text, const QString &category,
    const QString &scenario_kind, const QStringList &prompt_types,
    const QStringList &optimizations, const QStringList &devices,
    const nlohmann::json &fields, const nlohmann::json &values,
    const QString &unsupported_reason) {
  QString description = short_description;
  if (devices.empty())
    description += unsupported_reason.isEmpty()
                       ? QString(" (No Supported Device)")
                       : " (Not supported: " + unsupported_reason + ")";
  m_header_widget = new EPExpandableHeaderWidget(
      ep_name, description, help_text, category, scenario_kind, prompt_types,
      optimizations, this);
  m_content_widget = new ContentWidget(fields, values, devices, this);

  ExpandableWidget::SetupUi(m_header_widget, m_content_widget);

  if (devices.empty()) setEnabled(false);
}

void EPExpandableWidget::SetupConnections() {
  connect(m_header_widget, &EPExpandableHeaderWidget::AddButtonClicked, this,
          &EPExpandableWidget::AddButtonClicked);
  connect(m_header_widget, &EPExpandableHeaderWidget::DeleteButtonClicked, this,
          &EPExpandableWidget::DeleteButtonClicked);
  connect(m_header_widget, &EPExpandableHeaderWidget::SelectionChanged, this,
          &EPExpandableWidget::OnSelectionChanged);
}

void EPExpandableWidget::SetSelected(bool selected) const {
  m_header_widget->SetChecked(selected);
}

nlohmann::json EPExpandableWidget::GetConfiguration() {
  return m_content_widget->GetConfiguration();
}

void EPExpandableWidget::OnSelectionChanged(bool is_selected) {
  if (expand_button_->isChecked()) expand_button_->click();
  expand_button_->setVisible(is_selected);
  emit SelectionChanged(is_selected);
}
