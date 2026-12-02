#ifndef RESULTS_HISTORY_ENTRY_WIDGET_H_
#define RESULTS_HISTORY_ENTRY_WIDGET_H_

#include "core/types.h"
#include "ui_results_history_entry_widget.h"

/**
 * @class ResultsHistoryEntryWidget
 * @brief Widget for individual benchmark result history entries.
 */
class ResultsHistoryEntryWidget : public QWidget {
  Q_OBJECT

 public:
  ResultsHistoryEntryWidget(const QString &name, const QDateTime &dateTime,
                            bool passed, const gui::MainScores &scores,
                            const QString &error_message,
                            const gui::SystemInfoDetails &sys_info,
                            const QString &config_file_comment,
                            const QStringList &optimizations,
                            const QString &category,
                            QWidget *parent = nullptr);

  /**
   * @brief Sets the visual selection state of the widget
   */
  void SetSelected(bool selected);

  /**
   * @brief Checks if the benchmark passed. 
   */
  bool IsPassed();

 signals:
  void OpenButtonClicked();
  void SelectionBoxChecked(bool checked);

 private:
  Ui::ResultsHistoryEntryWidget ui_;
  bool is_passed_;
};

#endif  // RESULTS_HISTORY_ENTRY_WIDGET_H_