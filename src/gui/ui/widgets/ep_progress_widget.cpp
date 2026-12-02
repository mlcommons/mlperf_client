#include "ep_progress_widget.h"

#include <QFontMetrics>
#include <QFrame>
#include <QHBoxLayout>
#include <QLabel>
#include <QResizeEvent>
#include <QStyle>
#include <QVBoxLayout>

#include "core/gui_utils.h"
#include "elided_label.h"

namespace {
const QString kTasksSeparator = QStringLiteral("  ·  ");
constexpr int kTasksSpacing = 6;
}  // namespace

EPProgressWidget::EPProgressWidget(const QString &name,
                                   const QString &description,
                                   const QString &icon_path,
                                   const QString &long_name,
                                   const QString &model_name,
                                   const QString &scenario_kind,
                                   const QStringList &tasks, QWidget *parent)
    : QWidget(parent),
      ep_name_(name),
      ep_description_(description),
      ep_long_name_(long_name),
      model_name_(model_name),
      icon_path_(icon_path),
      scenario_kind_(scenario_kind),
      tasks_(tasks) {
  SetupUI();
}

void EPProgressWidget::SetProgress(int total_steps, int current_step) {
  if (total_steps != 0) {
    progress_label_->setText(
        QString("%1/%2").arg(current_step).arg(total_steps));
  }
}

QString EPProgressWidget::GetIconPath() const { return icon_path_; }

void EPProgressWidget::Start() { progress_label_->setText("N/A"); }

void EPProgressWidget::SetCompleted(bool success) {
  progress_label_->setProperty("color", success ? "green" : "red");
  progress_label_->style()->unpolish(progress_label_);
  progress_label_->style()->polish(progress_label_);
}

QString EPProgressWidget::GetName() const { return ep_name_; }

QString EPProgressWidget::GetLongName() const { return ep_long_name_; }

void EPProgressWidget::SetTransparent(bool transparent) {
  if (transparent) {
    this->setProperty("transparent", "true");
  } else {
    this->setProperty("transparent", "false");
  }
  this->style()->unpolish(this);
  this->style()->polish(this);
}

void EPProgressWidget::SetupUI() {
  content_frame_ = new QFrame(this);
  auto content_layout = new QVBoxLayout(content_frame_);
  content_layout->setContentsMargins(0, 0, 0, 0);
  content_layout->setSpacing(4);
  auto header_layout = new QHBoxLayout();
  header_layout->setContentsMargins(0, 0, 0, 0);
  header_layout->setSpacing(10);
  auto name_icon_layout = new QGridLayout();
  name_icon_layout->setContentsMargins(0, 0, 0, 0);
  name_icon_layout->setSpacing(4);
  // Icon
  icon_label_ = new QLabel(content_frame_);
  icon_label_->setFixedSize(24, 24);
  icon_label_->setPixmap(QPixmap(icon_path_).scaled(icon_label_->size()));
  name_icon_layout->addWidget(icon_label_, 0, 0, 2, 1);

  model_label_ = new QLabel(model_name_, content_frame_);
  model_label_->setProperty("class", "large_strong_label");

  ep_name_label_ = new QLabel(ep_long_name_, content_frame_);
  ep_name_label_->setProperty("class", "small_strong_label");
  ep_name_label_->setWordWrap(true);

  name_icon_layout->addWidget(model_label_, 0, 1, 1, 1);
  name_icon_layout->addWidget(ep_name_label_, 1, 1, 1, 1);
  header_layout->addLayout(name_icon_layout, 1);

  // Progress Label
  progress_label_ = new QLabel(content_frame_);
  progress_label_->setProperty("class", "large_strong_label");
  progress_label_->setToolTip(scenario_kind_ == "Agentic"
                                  ? "Completed Prompt Files / Total Prompt Files"
                                  : "Completed Prompts / Total Prompts");
  header_layout->addWidget(progress_label_);
  content_layout->addLayout(header_layout);

  QStringList short_tasks;
  for (const QString &task : tasks_)
    short_tasks << gui::utils::PromptTaskShortName(task);
  tasks_text_ = tasks_.join(kTasksSeparator);
  short_tasks_text_ = short_tasks.join(kTasksSeparator);
  kind_badge_ =
      gui::utils::CreateScenarioKindBadge(scenario_kind_, content_frame_, true);
  tasks_label_ = new ElidedLabel(short_tasks_text_, content_frame_);
  tasks_label_->setObjectName("ep_progress_tasks_label");
  tasks_label_->SetPreferredLineCount(2);
  auto tasks_layout = new QHBoxLayout();
  // Line up with the name column, to the right of the icon.
  tasks_layout->setContentsMargins(
      icon_label_->width() + name_icon_layout->horizontalSpacing(), 0, 0, 0);
  tasks_layout->setSpacing(kTasksSpacing);
  tasks_layout->addWidget(kind_badge_, 0, Qt::AlignTop);
  tasks_layout->addWidget(tasks_label_, 1);
  content_layout->addLayout(tasks_layout);

  QStringList tip_lines = {
      QString("%1 (%2)").arg(model_name_, scenario_kind_),
      QString("%1 [%2]").arg(ep_long_name_, ep_description_)};
  if (!tasks_.isEmpty()) tip_lines << "" << "Tests: " + tasks_.join(", ");
  setToolTip(tip_lines.join('\n'));

  auto main_layout = new QHBoxLayout(this);
  main_layout->setContentsMargins(10, 6, 10, 8);
  main_layout->setSpacing(0);
  main_layout->addWidget(content_frame_);

  setAttribute(Qt::WA_StyledBackground, true);
  setProperty("transparent", "false");
}

void EPProgressWidget::resizeEvent(QResizeEvent *event) {
  QWidget::resizeEvent(event);
  UpdateTasksText();
}

void EPProgressWidget::UpdateTasksText() {
  kind_badge_->ensurePolished();
  tasks_label_->ensurePolished();
  const QMargins margins = layout()->contentsMargins();
  const int line_width = width() - margins.left() - margins.right() -
                         icon_label_->width() -
                         kind_badge_->sizeHint().width() - 2 * kTasksSpacing;
  // Full names when they fit in the label's two lines, short ones otherwise.
  const int full_width =
      QFontMetrics(tasks_label_->font()).horizontalAdvance(tasks_text_);
  tasks_label_->SetText(full_width <= line_width * 17 / 10 ? tasks_text_
                                                           : short_tasks_text_);
  tasks_label_->updateGeometry();
}
