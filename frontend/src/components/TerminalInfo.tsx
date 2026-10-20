import { Info } from "lucide-react";
import type { Method } from "@/lib/terminal";

export default function TerminalInfo({ method, receipt }: { method?: Method; receipt: string }) {
  if (!method) return null;
  return <details className="my-3 border-l-2 border-slate-700 pl-3 text-xs text-slate-400">
    <summary className="w-fit cursor-pointer list-none text-sky-300"><span className="inline-flex items-center gap-1.5"><Info size={14} />Info: {method.title}</span></summary>
    <dl className="mt-3 grid gap-3 leading-relaxed sm:grid-cols-[7rem_minmax(0,1fr)]">
      {[ ["Measures", method.measures], ["Why it matters", method.why], ["Inputs", method.inputs], ["Source receipt", receipt],
        ["Method", method.formula], ["Interpretation", method.interpretation], ["Validation", method.validation],
        ["Limitations", method.limitations.join(" ")], ["Dependencies", method.dependencies.join(" ")], ["Version", method.version] ].map(([label, value]) =>
          <div key={label} className="contents"><dt className="font-medium text-slate-300">{label}</dt><dd className="min-w-0 break-words">{value}</dd></div>)}
      {!!method.references.length && <><dt>Further reading</dt><dd className="flex flex-wrap gap-3">{method.references.map(reference =>
        <a key={reference.url} href={reference.url} target="_blank" rel="noreferrer" className="text-sky-300 underline">{reference.label}</a>)}</dd></>}
    </dl>
  </details>;
}
