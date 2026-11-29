import fs from 'node:fs';
import path from 'node:path';
import { defineConfig } from 'vite';

const LOGO_DIR = path.resolve(process.cwd(), 'public/assets/logo');
const LOGO_EXTENSIONS = /\.(png|jpe?g|webp|svg|avif|gif)$/i;

function resolveBrandLogoPath() {
  if (!fs.existsSync(LOGO_DIR)) return null;
  const files = fs
    .readdirSync(LOGO_DIR)
    .filter((f) => LOGO_EXTENSIONS.test(f))
    .sort();
  return files.length > 0 ? `/assets/logo/${files[0]}` : null;
}

function krishLogoPlugin() {
  const virtualId = 'virtual:krish-logo';
  const resolvedId = `\0${virtualId}`;
  return {
    name: 'krish-logo-resolver',
    resolveId(id) {
      if (id === virtualId) return resolvedId;
    },
    load(id) {
      if (id === resolvedId) {
        const logoUrl = resolveBrandLogoPath();
        return `export default ${JSON.stringify(logoUrl)};`;
      }
    },
  };
}

export default defineConfig({
  plugins: [krishLogoPlugin()],
  build: {
    chunkSizeWarningLimit: 800,
    rollupOptions: {
      output: {
        manualChunks: {
          'vendor-three': ['three'],
        },
      },
    },
  },
});
