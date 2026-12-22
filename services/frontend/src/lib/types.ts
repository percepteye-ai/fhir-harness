export interface TrajectoryTurn {
  turn: number;
  text: string;
  thinking: string;
  tool_calls: string[];
  code: string;
  tool_results: string[];
}

export interface RunEvent {
  type:
    | "queued"
    | "preparing"
    | "start"
    | "system_prompt"
    | "assistant"
    | "code"
    | "tool_result"
    | "nudge"
    | "terminated"
    | "done"
    | "error";
  message?: string;
  rollout_id?: string;
  agent_mode?: string;
  model?: string;
  max_turns?: number;
  system_prompt?: string;
  instruction?: string;
  turn?: number;
  text?: string;
  thinking?: string;
  tool_calls?: string[];
  finish_reason?: string;
  code?: string;
  tool?: string;
  result?: string;
  reason?: string;
  turns?: number;
  trace_id?: string;
}

export interface PromptsResponse {
  agent_mode: string;
  system_prompt: string;
  instruction: string;
}

export interface SectionResult {
  name: string;
  status: "complete" | "brief" | "truncated" | "timeout" | "failed" | "no_chart";
  text: string | null;
  seconds: number;
  error: string | null;
}

export type ReportEvent =
  | { type: "start"; sections: string[]; total_s: number }
  | ({ type: "section" } & SectionResult)
  | { type: "done"; complete: number; total: number; seconds: number }
  | { type: "error"; message: string };

export interface ReportSectionsResponse {
  sections: Record<string, string>;
  total_s: number;
}
