"use client";
import { CartesianGrid, Line, LineChart, Bar, BarChart, ResponsiveContainer, Tooltip, XAxis, YAxis, Scatter, ScatterChart, ZAxis } from "recharts";
import type { TerminalStudy, TerminalTicker } from "@/lib/terminal";

const tooltip = { background: "#0f172a", border: "1px solid #334155", fontSize: 12 };
export function PriceChart({ data }: { data: TerminalTicker["chart"] }) {
  return <div className="h-72 min-w-0" role="img" aria-label="Adjusted daily close and moving averages">
    <ResponsiveContainer width="100%" height="100%"><LineChart data={data} margin={{ top: 12, right: 8, left: -15, bottom: 0 }}>
      <CartesianGrid stroke="#1e293b" vertical={false} /><XAxis dataKey="session" minTickGap={50} tick={{ fontSize: 11, fill: "#94a3b8" }} />
      <YAxis domain={["auto", "auto"]} tick={{ fontSize: 11, fill: "#94a3b8" }} /><Tooltip contentStyle={tooltip} />
      <Line name="Adjusted close" dataKey="close" stroke="#38bdf8" dot={false} isAnimationActive={false} />
      <Line name="SMA 50" dataKey="sma50" stroke="#34d399" dot={false} isAnimationActive={false} />
      <Line name="SMA 200" dataKey="sma200" stroke="#fbbf24" dot={false} isAnimationActive={false} />
    </LineChart></ResponsiveContainer>
  </div>;
}
export function StudyCharts({ study }: { study: TerminalStudy }) {
  return <div className="grid min-w-0 gap-6 xl:grid-cols-2">
    <div className="min-w-0"><h3 className="mb-2 text-sm font-medium">Unconditional net-return distribution</h3>
      <div className="h-64" role="img" aria-label="Historical net-return histogram"><ResponsiveContainer width="100%" height="100%">
        <BarChart data={study.baseline.histogram} margin={{ left: -15, right: 8, bottom: 10 }}>
          <CartesianGrid stroke="#1e293b" vertical={false} /><XAxis dataKey="low" tickFormatter={value => `${Number(value).toFixed(1)}%`} tick={{ fontSize: 11, fill: "#94a3b8" }} />
          <YAxis allowDecimals={false} tick={{ fontSize: 11, fill: "#94a3b8" }} /><Tooltip contentStyle={tooltip} /><Bar dataKey="count" name="Observations" fill="#38bdf8" isAnimationActive={false} />
        </BarChart></ResponsiveContainer></div></div>
    <div className="min-w-0"><h3 className="mb-2 text-sm font-medium">Bootstrap illustration · gross starting value 100</h3>
      {study.bootstrap.paths ? <div className="h-64" role="img" aria-label="Uncalibrated bootstrap quantile paths"><ResponsiveContainer width="100%" height="100%">
        <LineChart data={study.bootstrap.cone} margin={{ left: -15, right: 8, bottom: 10 }}>
          <CartesianGrid stroke="#1e293b" vertical={false} /><XAxis dataKey="session" tick={{ fontSize: 11, fill: "#94a3b8" }} />
          <YAxis domain={["auto", "auto"]} tick={{ fontSize: 11, fill: "#94a3b8" }} /><Tooltip contentStyle={tooltip} />
          {(["p10", "p25", "p50", "p75", "p90"] as const).map((key, i) => <Line key={key} dataKey={key} dot={false} stroke={["#fbbf24", "#64748b", "#34d399", "#64748b", "#fbbf24"][i]} isAnimationActive={false} />)}
        </LineChart></ResponsiveContainer></div> : <p className="py-8 text-sm text-amber-200">Insufficient complete historical return blocks.</p>}
      <p className="text-xs text-slate-400">{study.bootstrap.paths} paths · 5-session blocks · not a calibrated price forecast.</p>
    </div>
  </div>;
}

export function PathsChart({ paths, label }: { paths: { name: string; values: number[] }[]; label: string }) {
  const length = Math.max(0, ...paths.map(path => path.values.length));
  const data = Array.from({ length }, (_, session) => Object.fromEntries([["session", session], ...paths.map(path => [path.name, path.values[session] ?? null])]));
  return <div className="h-72 min-w-0" role="img" aria-label={label}><ResponsiveContainer width="100%" height="100%"><LineChart data={data}>
    <CartesianGrid stroke="#1e293b" vertical={false} /><XAxis dataKey="session" tick={{ fontSize: 10, fill: "#94a3b8" }} /><YAxis domain={["auto", "auto"]} tick={{ fontSize: 10, fill: "#94a3b8" }} /><Tooltip contentStyle={tooltip} />
    {paths.map((path, i) => <Line key={path.name} dataKey={path.name} stroke={["#38bdf8", "#fbbf24", "#34d399", "#fb7185", "#a3e635"][i % 5]} dot={false} isAnimationActive={false} connectNulls={false} />)}
  </LineChart></ResponsiveContainer></div>;
}

export function OptionSurface({ data }: {data:{strike:number;dte:number;openInterest:number|null;side:string}[]}) {
  return <div className="my-4 h-72 min-w-0" role="img" aria-label="Strike expiration open-interest surface"><ResponsiveContainer width="100%" height="100%"><ScatterChart margin={{bottom:20,right:20,left:0,top:10}}>
    <CartesianGrid stroke="#1e293b"/><XAxis dataKey="strike" name="Strike" type="number" domain={["auto","auto"]} tick={{fontSize:10,fill:"#94a3b8"}} label={{value:"Strike",position:"bottom",fill:"#94a3b8"}}/>
    <YAxis dataKey="dte" name="DTE at capture" type="number" tick={{fontSize:10,fill:"#94a3b8"}}/><ZAxis dataKey="openInterest" name="Open interest" range={[30,300]}/><Tooltip contentStyle={tooltip} cursor={{strokeDasharray:"3 3"}}/>
    <Scatter name="Calls" data={data.filter(r=>r.side==="call"&&r.openInterest!=null)} fill="#38bdf8" isAnimationActive={false}/><Scatter name="Puts" data={data.filter(r=>r.side==="put"&&r.openInterest!=null)} fill="#fbbf24" isAnimationActive={false}/>
  </ScatterChart></ResponsiveContainer></div>;
}
