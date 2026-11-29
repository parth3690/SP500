import Link from "next/link";
import { LEGACY_FEATURES } from "@/lib/legacy";
import LegacyMoveFinder from "@/components/LegacyMoveFinder";

const guide = [
  ["Bayes", "Historical label: posterior >60% / <40%", "The old implementation substituted RSI thresholds; it did not estimate a Bayesian posterior. No probability is restored."],
  ["GBM", "Historical rule: upside at least 2× downside; lower path below −20%", "Price drift and realized volatility assumptions do not establish a calibrated forecast. Use History Lab for explicit historical studies."],
  ["Itô", "Historical rule: gamma + catalyst / theta >0.05 per day", "The old guide always returned Review. Requires dated contract Greeks, catalyst evidence and consistent units."],
  ["Black-Scholes", "Historical rule: IV rank <20 or >70 / IV 40–60", "The old guide always returned Review. Realized volatility is not IV rank; dated option quotes and pricing inputs are required."],
  ["Markowitz", "Historical rule: Sharpe >1 and correlation <0.3 / correlation >0.8", "The old implementation substituted beta thresholds. Portfolio returns, weights, covariance and costs are required for actual portfolio analysis."],
  ["Monte Carlo", "Historical rule: P(+20%) >2× P(−20%)", "The old deterministic path heuristic was not a calibrated probability model. Terminal bootstrap illustrations remain explicitly uncalibrated."],
];
export default function LegacyPage() {
  const groups = [...new Set(LEGACY_FEATURES.map(item => item.group))];
  return <main className="mx-auto max-w-7xl px-4 py-8 text-slate-100">
    <h1 className="text-2xl font-semibold">Legacy research</h1>
    <p className="mt-3 max-w-4xl text-sm leading-relaxed text-slate-400">Earlier Alpha workflows, SEC fund research and their current equivalents. Open the existing tools below; your saved lists and journals stay in their original stores. Research scores and option ideas are unvalidated heuristics. Missing data, calibration or costs do not authorize a trade.</p>
    <nav aria-label="Legacy sections" className="my-5 flex flex-wrap gap-3 text-sm text-sky-300">{groups.map((group, i) => <a key={group} href={`#legacy-group-${i}`}>{group}</a>)}<a href="#screening-guide">Screening guide</a><a href="#move-finder">Move Finder</a></nav>
    <aside className="rounded-lg border border-sky-900 bg-sky-950/30 p-4">
      <h2 className="font-semibold">SEC fund research is preserved</h2>
      <p className="mt-2 text-sm text-slate-300">Manager catalog, filing periods, holdings, option/non-option filters, cover reconciliation, original SEC links, source receipts, refresh and complete-submission import remain available.</p>
      <Link className="mt-3 inline-block rounded-md bg-sky-400 px-3 py-2 text-sm font-semibold text-slate-950" href="/research/funds" prefetch={false}>Open SEC Fund Filings</Link>
      <p className="mt-2 text-xs text-slate-400">Live archive downloads need a real SEC contact identity. The fund page reports missing configuration or access errors and preserves previously loaded filings.</p>
    </aside>
    {groups.map((group, i) => <section key={group} id={`legacy-group-${i}`} className="mt-8 scroll-mt-24" aria-labelledby={`legacy-title-${i}`}>
      <h2 id={`legacy-title-${i}`} className="text-lg font-semibold">{group}</h2>
      <div className="mt-3 grid gap-4 md:grid-cols-2">{LEGACY_FEATURES.filter(item => item.group === group).map(item => <article key={item.id} className="min-w-0 rounded-lg border border-slate-800 p-4">
        <h3 className="font-medium"><Link href={item.href} prefetch={false} className="text-sky-300 hover:underline">{item.title}</Link></h3>
        <p className="mt-1 text-xs text-slate-500">{item.status}</p><p className="mt-3 text-sm leading-relaxed text-slate-300">{item.purpose}</p>
        <details className="mt-3 text-xs leading-relaxed text-slate-400"><summary className="cursor-pointer">Info: {item.title}</summary><dl className="mt-3 space-y-2">{([ ["Method", item.method], ["Source", item.source], ["Freshness", item.freshness], ["Limitations", item.limits], ["Validation", item.validation] ]).map(([label, value]) => <div key={label}><dt className="font-medium text-slate-300">{label}</dt><dd>{value}</dd></div>)}</dl></details>
      </article>)}</div>
    </section>)}
    <section id="screening-guide" className="mt-8 scroll-mt-24 rounded-lg border border-slate-800 p-4" aria-labelledby="screening-title">
      <h2 id="screening-title" className="text-lg font-semibold">Quantitative Stock Screening · historical guide</h2>
      <p className="mt-2 text-sm text-amber-200">Recovered method reference. The former Pass/Fail and suggested-next-move outputs lacked the claimed inputs or calibration; they are preserved as documented historical rules below, not fabricated live results.</p>
      <div className="mt-3 overflow-x-auto"><table className="w-full min-w-[600px] text-left text-sm"><thead><tr><th className="p-2">Method</th><th className="p-2">Former rule</th><th className="p-2">Current evidence / dependency</th></tr></thead><tbody>{guide.map(([name, rule, reason]) => <tr key={name} className="border-t border-slate-800"><th className="p-2 font-medium">{name}</th><td className="p-2 text-slate-400">{rule}</td><td className="p-2 text-slate-400">{reason}</td></tr>)}</tbody></table></div>
      <p className="mt-3 text-xs text-slate-500">Source: Alpha ticker guide at Git 4bbda34. Historical thresholds are not validated recommendations. No backend-calibrated screening result exists for this six-method composite.</p>
      <div className="mt-3 flex gap-4 text-sm text-sky-300"><Link href="/research">Open ticker research</Link><Link href="/terminal?tab=history">Open History Lab</Link><Link href="/terminal?tab=options">Open option evidence</Link></div>
    </section>
    <LegacyMoveFinder />
  </main>;
}
