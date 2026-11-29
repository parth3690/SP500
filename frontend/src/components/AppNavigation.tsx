"use client";

import Link from "next/link";
import { usePathname, useRouter, useSearchParams } from "next/navigation";
import clsx from "clsx";
import { homeView, MARKET_TOOLS, PRIMARY_VIEWS } from "@/lib/navigation";

export default function AppNavigation() {
  const pathname = usePathname();
  const params = useSearchParams();
  const router = useRouter();
  const active = pathname === "/legacy" ? "legacy" : pathname === "/terminal" ? "terminal" : pathname.startsWith("/research") ? "research" : pathname === "/alerts" || pathname === "/lists" ? "lists" : "markets";
  const view = homeView(params);
  const secondary = pathname === "/" && view !== "sp500";

  return (
    <nav aria-label="Main navigation" className="sticky top-0 z-20 border-b border-slate-800 bg-slate-950/95 backdrop-blur">
      <div className="mx-auto flex max-w-[1600px] flex-wrap items-center gap-1 px-4 py-2">
        {PRIMARY_VIEWS.map(item => (
          <Link key={item.id} href={item.href} prefetch={false}
            aria-current={active === item.id ? "page" : undefined}
            className={clsx("rounded-md px-3 py-2 text-sm font-medium transition-colors",
              active === item.id ? "bg-slate-100 text-slate-900" : "text-slate-300 hover:bg-slate-800 hover:text-white")}>
            {item.label}
          </Link>
        ))}
        <label className="ml-auto flex min-w-0 items-center gap-2 text-xs text-slate-400">
          More
          <select aria-label="More views" value={secondary ? view : ""}
            onChange={e => router.push(`/?view=${e.target.value}`)}
            className="w-44 max-w-full rounded-md border border-slate-700 bg-slate-900 px-2 py-2 text-sm text-slate-200">
            <option value="" disabled>Tools & reports</option>
            <optgroup label="Market tools">
              <option value="today">Today</option>
              <option value="alpha">Alpha Candidates</option>
              <option value="journal">Portfolio & Journal</option>
              {MARKET_TOOLS.map(item => <option key={item.id} value={item.id}>{item.label}</option>)}
            </optgroup>
            <optgroup label="System reports">
              <option value="models">Model Health</option>
              <option value="data">Data Health</option>
            </optgroup>
          </select>
        </label>
      </div>
    </nav>
  );
}
