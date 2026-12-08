import express from 'express';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createOsBridge } from './src/server/osBridge.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT || 3000);
const HOST = process.env.HOST || '0.0.0.0';
const DATA_DIR = process.env.SYNAPSE_DATA_DIR
  ? path.resolve(process.env.SYNAPSE_DATA_DIR)
  : path.join(__dirname, '.synapse-data');

async function main() {
  const app = express();
  const bridge = createOsBridge({
    workspaceDir: __dirname,
    dataDir: DATA_DIR,
  });

  app.use('/api/os', bridge.router);

  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.join(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  const server = http.createServer(app);
  server.listen(PORT, HOST, () => {
    console.log(`SYNAPSE-CLS Observatory server listening on http://${HOST}:${PORT}`);
  });

  const gracefulShutdown = async () => {
    await bridge.shutdownAll();
    server.close(() => process.exit(0));
    setTimeout(() => process.exit(0), 2000);
  };

  process.on('SIGINT', () => {
    void gracefulShutdown();
  });
  process.on('SIGTERM', () => {
    void gracefulShutdown();
  });
}

main().catch((err) => {
  console.error('Failed to start SYNAPSE-CLS Observatory server:', err);
  process.exit(1);
});
