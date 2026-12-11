import type { Metadata } from "next";
import { Compare } from "@/components/Compare";

export const metadata: Metadata = { title: "Compare | ScholarRAG" };

export default function Page() {
  return <Compare />;
}
