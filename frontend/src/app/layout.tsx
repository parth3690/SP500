import "./globals.css";

import type { Metadata } from "next";
import { Suspense, type ReactNode } from "react";
import AppNavigation from "@/components/AppNavigation";

export const metadata: Metadata = {
  title: "Alpha Market Research",
  description: "S&P 500, Nasdaq-100, custom watchlists, alerts, and individual stock research."
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body>
        <Suspense><AppNavigation /></Suspense>
        {children}
      </body>
    </html>
  );
}
