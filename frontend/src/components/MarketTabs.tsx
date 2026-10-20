import Link from "next/link";
import clsx from "clsx";

export default function MarketTabs({ market }: { market: "sp500" | "nasdaq100" }) {
  return <nav aria-label="Market universe" className="mx-auto flex max-w-[1600px] gap-6 border-b border-slate-800 px-4 pt-4 text-sm">
    {([{ id: "sp500", label: "S&P 500 (SPY)", href: "/" }, { id: "nasdaq100", label: "Nasdaq-100 (QQQ)", href: "/nasdaq" }] as const).map(item =>
      <Link key={item.id} href={item.href} prefetch={false} aria-current={item.id === market ? "page" : undefined}
        className={clsx("border-b-2 pb-3 font-medium", item.id === market ? "border-sky-400 text-sky-300" : "border-transparent text-slate-400 hover:text-white")}>{item.label}</Link>)}
  </nav>;
}
