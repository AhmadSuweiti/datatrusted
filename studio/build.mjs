import { copyFile, mkdir } from "node:fs/promises";
await mkdir("dist", { recursive: true });
for (const name of ["index.html", "style.css"]) await copyFile("src/" + name, "dist/" + name);
