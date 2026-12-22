import ReportRunner from "@/components/ReportRunner";

export default function ReportPage() {
  return (
    <section className="px-6 py-12">
      <div className="max-w-6xl mx-auto">
        <div className="label mb-2">Time-limited</div>
        <h1 className="font-display text-[34px] text-[var(--ink)]">Report</h1>
        <p className="mt-2 text-[15px] text-[var(--ink-soft)] max-w-2xl">
          Writes every section at once from one read of the chart. Each section appears as soon as it is ready.
        </p>
        <div className="mt-8">
          <ReportRunner />
        </div>
      </div>
    </section>
  );
}
