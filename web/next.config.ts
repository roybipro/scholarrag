import { fileURLToPath } from "node:url";
import type { NextConfig } from "next";

const config: NextConfig = {
  reactStrictMode: true,
  // Pin the workspace root so a lockfile elsewhere on the machine is never picked up.
  turbopack: { root: fileURLToPath(new URL(".", import.meta.url)) },
};

export default config;
