import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { defineConfig } from 'vite';

const ROOT_DIR = path.dirname(fileURLToPath(import.meta.url));

export default defineConfig({
  root: path.resolve(ROOT_DIR, 'examples/vanilla'),
  resolve: {
    alias: [
      {
        find: 'banana-live2d-player/lipsync',
        replacement: path.resolve(ROOT_DIR, 'src/lipsync.ts'),
      },
      {
        find: 'banana-live2d-player/tracking',
        replacement: path.resolve(ROOT_DIR, 'src/tracking.ts'),
      },
      {
        find: 'banana-live2d-player',
        replacement: path.resolve(ROOT_DIR, 'src/index.ts'),
      },
    ],
  },
  server: {
    port: 5174,
    host: true,
  },
});
