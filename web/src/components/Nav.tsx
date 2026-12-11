"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import { api } from "@/lib/api";

export function Nav() {
  const path = usePathname();
  const [online, setOnline] = useState<boolean | null>(null);

  useEffect(() => {
    let alive = true;
    const ping = () =>
      api.health().then(
        () => alive && setOnline(true),
        () => alive && setOnline(false),
      );
    ping();
    const t = setInterval(ping, 15000);
    return () => {
      alive = false;
      clearInterval(t);
    };
  }, []);

  const link = (href: string, label: string) => (
    <Link href={href} aria-current={path === href ? "page" : undefined}>
      {label}
    </Link>
  );

  return (
    <header className="nav">
      <Link href="/" className="wordmark">
        ScholarRAG
      </Link>
      <nav aria-label="Main">
        {link("/", "Ask")}
        {link("/compare", "Compare")}
        {link("/library", "Library")}
      </nav>
      <p className="status" data-online={online ?? undefined} role="status">
        {online === null ? "Connecting to API" : online ? "API connected" : "API offline: run scholarrag serve"}
      </p>
    </header>
  );
}
