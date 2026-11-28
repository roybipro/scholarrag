import type { Metadata } from "next";
import { Literata, Schibsted_Grotesk } from "next/font/google";
import { Nav } from "@/components/Nav";
import "./globals.css";

const reading = Literata({ subsets: ["latin"], variable: "--font-reading", display: "swap" });
const ui = Schibsted_Grotesk({ subsets: ["latin"], variable: "--font-ui", display: "swap" });

export const metadata: Metadata = {
  title: "ScholarRAG",
  description: "Ask questions of your research papers and check every claim against its source.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={`${reading.variable} ${ui.variable}`}>
      <body>
        <a className="skip" href="#main">
          Skip to content
        </a>
        <Nav />
        <main id="main">{children}</main>
      </body>
    </html>
  );
}
