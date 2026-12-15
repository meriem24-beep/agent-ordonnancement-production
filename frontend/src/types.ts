export interface Health {
  status: string; version: string; dataset_ready: boolean; model_ready: boolean;
  llm_ready: boolean; ortools: boolean; auth_required: boolean;
}
export interface Kpis {
  orders: number; operations: number; makespan_minutes: number; late_orders: number;
  total_tardiness_days: number; weighted_tardiness: number; objective: number;
  first_start: string; last_end: string;
  machine_load: { machine_id: string; machine_name: string; machine_type: string; operations: number; busy_minutes: number; utilization: number }[];
}
export interface ScheduleRow {
  operation_id: string; order_id: string; sequence: number; machine_id: string; operator_id: string;
  start: string; end: string; duration_minutes: number; machine_type: string; product_family: string;
}
export interface OrderMetric { order_id: string; due_date: string; completion: string; tardiness_days: number; priority: string }
export interface Validation { status: "PASS" | "FAIL"; errors: string[]; warnings: string[]; scheduled_operations: number }
export interface SchedulePayload {
  method: string; status: string; kpis: Kpis; validation: Validation; order_metrics: OrderMetric[];
  schedule: ScheduleRow[]; comparison: Record<string, { status: string; seconds: number; objective?: number }>;
  notes: string[]; seconds: number | null; suggested_replan_at: string;
}
export interface Order {
  order_id: string; product_family: string; quantity: number; release_date: string; due_date: string;
  priority: string; material: string; variant: string; plate_ids: string;
}
export interface QualitySummary {
  order_id: string; plates: number; defects: Record<string, number>; abstentions: number;
  rework_minutes: number; mean_confidence: number;
}
export interface ScenarioPayload {
  meta: Record<string, string | number>; orders: Order[]; operations: unknown[]; machines: { machine_id: string; machine_name: string; machine_type: string }[];
  operators: { operator_id: string; operator_name: string; skills: string }[];
  quality: QualitySummary[]; quality_enabled: boolean;
}
export interface DatasetMeta {
  name: string; kaggle_url: string; uci_url: string; doi: string; license: string; authors: string; citation: string; rows: number; features: number;
}
export interface DatasetSummary {
  quality: {
    rows: number; columns: number; missing_values: number; duplicate_rows: number; constant_features: string[];
    dropped_rows_multiple_or_no_label: number; class_distribution: Record<string, number>; imbalance_ratio: number;
  };
  features: { feature: string; mean: number; std: number; min: number; "50%": number; max: number }[];
  source: Record<string, string>; meta: DatasetMeta;
}
export interface PlateRow { plate_id: number; fault: string; [k: string]: number | string }
export interface Prediction {
  label: string; confidence: number; abstain: boolean; probabilities: Record<string, number>;
  factors: { feature: string; value: number; median: number; z: number; importance: number }[];
  action?: string; truth?: string;
}
export interface MlMetrics {
  best_model: string; trained_at: string;
  comparison: { model: string; cv_f1_macro: number; cv_f1_macro_std: number; cv_balanced_accuracy: number; cv_accuracy: number }[];
  test: {
    n_test: number; accuracy: number; balanced_accuracy: number; f1_macro: number; baseline_dummy_f1_macro: number;
    per_class: Record<string, { precision: number; recall: number; "f1-score": number; support: number }>;
    confusion_matrix: number[][]; labels: string[];
    abstention: { threshold: number; coverage: number; accuracy_retained: number; n_abstained: number };
  };
  feature_importance: { feature: string; importance: number; std: number }[];
  protocol: { n_train: number; n_test: number; cv_splits: number; leakage_control: string };
}
export interface Proposal {
  proposal_id: string; status: string; event_label: string; explanation: string[];
  kpis_before: Kpis; kpis_after: Kpis; validation: Validation; delayed_orders: string[]; frozen: number;
  comparison: { operation_id: string; order_id: string; machine_type: string; status: string; old_machine: string; new_machine: string; old_start: string; new_start: string }[];
  schedule: ScheduleRow[];
}
export interface EventDraft {
  type: "panne_machine" | "absence_operateur" | "commande_urgente"; target?: string; start?: string;
  duration_minutes?: number; family?: string; quantity?: number; due_date?: string | null;
}
export interface AskResult {
  answer: string; sources: { source: string; text: string; score: number }[]; generated_by: string;
  grounding: number | null; warning?: string;
}
export interface LlmReport {
  parameters: number; steps: number; val_perplexity: number; final_val_loss: number; seconds: number; device: string;
  config: Record<string, number>; corpus: Record<string, number>;
  history: { step: number; train_loss: number; val_loss: number }[];
  heldout_eval: { n: number; token_f1: number; grounding: number };
}
export interface AuditEvent { ts: string; action: string; [k: string]: unknown }
