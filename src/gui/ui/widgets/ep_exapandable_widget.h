#ifndef EP_EXPANDABLE_WIDGET_H_
#define EP_EXPANDABLE_WIDGET_H_

#include <QMap>
#include <nlohmann/json.hpp>

#include "expandable_widget.h"

class QGridLayout;
class QLabel;
class QCheckBox;
class QComboBox;
class ElidedLabel;
class JsonSchemaPair;

/**
 * @class ContentWidget
 * @brief Widget for displaying EP configuration contents.
 */
class ContentWidget : public QWidget {
  Q_OBJECT

 public:
  explicit ContentWidget(const nlohmann::json &fields,
                         const nlohmann::json &values,
                         const QStringList &devices, QWidget *parent = nullptr);

  nlohmann::json GetConfiguration();

 private:
  QGridLayout *main_layout_;
  QList<JsonSchemaPair *> m_json_schema_pairs;
  nlohmann::json original_values_;
  nlohmann::json initial_widget_values_;

  void SetupUi(const nlohmann::json &fields, const nlohmann::json &values,
               const QStringList &devices);
};

/**
 * @class EPExpandableHeaderWidget
 * @brief Expandable header widget for EPs.
 */
class EPExpandableHeaderWidget : public QWidget {
  Q_OBJECT

 public:
  explicit EPExpandableHeaderWidget(
      const QString &ep_name, const QString &short_description,
      const QString &help_text, const QString &category,
      const QString &scenario_kind, const QStringList &prompt_types,
      const QStringList &optimizations, QWidget *parent = nullptr);

  void SetDeletable(bool b);
  bool IsSelected() const;

  QString GetPromptsType() const;
  void SetPromptGroupTasks(const QMap<QString, QStringList> &group_tasks);

  void SetChecked(bool checked) const;
  int GetEPNameWidthHint() const;
  int GetEPNameWidth() const;
  void SetEPNameWidth(int width);

 signals:
  void AddButtonClicked();
  void DeleteButtonClicked();
  void SelectionChanged(bool is_selected);

 private:
  QCheckBox *m_select_button;
  QLabel *m_ep_name;
  QLabel *m_info_icon;
  ElidedLabel *m_tasks_label;
  QWidget *m_prompts_widget;
  QComboBox *m_prompts_box;
  QPushButton *m_add_button;
  QPushButton *m_delete_button;

  void SetupUi(const QString &ep_name, const QString &short_description,
               const QString &help_text, const QString &category,
               const QString &scenario_kind, const QStringList &prompt_types,
               const QStringList &optimizations);
  void SetupConnections();

 private slots:
  void SetSelected(bool selected);
};

/**
 * @class EPExpandableWidget
 * @brief Expandable widget for EPs management.
 */
class EPExpandableWidget : public ExpandableWidget {
  Q_OBJECT

 public:
  explicit EPExpandableWidget(
      const QString &ep_name, const QString &short_description,
      const QString &help_text, const QString &category,
      const QString &scenario_kind, const QStringList &prompt_types,
      const QStringList &optimizations, const QStringList &devices,
      const nlohmann::json &fields, const nlohmann::json &values,
      const QString &unsupported_reason, QWidget *parent);

  void SetDeletable(bool b);
  bool IsSelected() const;
  void SetSelected(bool selected) const;

  QString GetPromptsType() const;
  void SetPromptGroupTasks(const QMap<QString, QStringList> &group_tasks);

  int GetEPNameWidthHint() const;
  int GetEPNameWidth() const;
  void SetEPNameWidth(int width);

  nlohmann::json GetConfiguration();

 signals:
  void AddButtonClicked();
  void DeleteButtonClicked();
  void SelectionChanged(bool is_selected);

 private:
  EPExpandableHeaderWidget *m_header_widget;
  ContentWidget *m_content_widget;

  void SetupUi(const QString &ep_name, const QString &short_description,
               const QString &help_text, const QString &category,
               const QString &scenario_kind, const QStringList &prompt_types,
               const QStringList &optimizations, const QStringList &devices,
               const nlohmann::json &fields, const nlohmann::json &values,
               const QString &unsupported_reason);
  void SetupConnections();

 private slots:
  void OnSelectionChanged(bool is_selected);
};

#endif  // EP_EXPANDABLE_WIDGET_H_
