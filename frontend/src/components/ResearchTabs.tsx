import Link from "next/link";

export default function ResearchTabs({ active }: { active: "stocks" | "funds" }) {
  return <nav aria-label="Research views" className="mb-6 flex gap-6 border-b border-slate-800 text-sm">
    {[{ id: "stocks", name: "Stocks", href: "/research" }, { id: "funds", name: "Fund Filings", href: "/research/funds" }].map(tab =>
      <Link key={tab.id} href={tab.href} prefetch={false} aria-current={tab.id === active ? "page" : undefined}
        className={`border-b-2 pb-3 ${tab.id === active ? "border-sky-400 text-sky-300" : "border-transparent text-slate-400 hover:text-white"}`}>{tab.name}</Link>)}
  </nav>;
}
