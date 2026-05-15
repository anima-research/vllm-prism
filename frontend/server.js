const http = require('http');
const fs = require('fs');
const path = require('path');

const PORT = process.env.PORT || 3000;
const PASSWORD = process.env.SITE_PASSWORD || 'probe-chat';

// Named backends — proxy /api/<name>/* → backend URL.
// Override per-name with BACKEND_<UPPERCASE_NAME>, or add new entries by
// listing names in PRISM_BACKENDS (comma-separated, defaults to "primary").
const backendNames = (process.env.PRISM_BACKENDS || 'primary').split(',').map(s => s.trim()).filter(Boolean);
const BACKENDS = Object.fromEntries(
  backendNames.map((name, i) => [
    name,
    process.env[`BACKEND_${name.toUpperCase()}`] || `http://localhost:${8000 + i}`,
  ])
);
// Legacy: /api/* (no name) routes to the first backend
const DEFAULT_BACKEND = Object.values(BACKENDS)[0];

const STATIC = __dirname;

const MIME = {
  '.html': 'text/html',
  '.css': 'text/css',
  '.js': 'application/javascript',
  '.json': 'application/json',
  '.png': 'image/png',
  '.svg': 'image/svg+xml',
};

function checkAuth(req, res) {
  const auth = req.headers.authorization;
  if (!auth || !auth.startsWith('Basic ')) {
    res.writeHead(401, { 'WWW-Authenticate': 'Basic realm="Emotion Probe Chat"' });
    res.end('Authentication required');
    return false;
  }
  const [, pass] = Buffer.from(auth.split(' ')[1], 'base64').toString().split(':');
  if (pass !== PASSWORD) {
    res.writeHead(401, { 'WWW-Authenticate': 'Basic realm="Emotion Probe Chat"' });
    res.end('Invalid credentials');
    return false;
  }
  return true;
}

function proxyRequest(req, res, backendUrl, stripPrefix) {
  const targetPath = req.url.replace(stripPrefix, '');
  const targetUrl = new URL(targetPath || '/', backendUrl);

  const options = {
    hostname: targetUrl.hostname,
    port: targetUrl.port,
    path: targetUrl.pathname + targetUrl.search,
    method: req.method,
    headers: { ...req.headers, host: targetUrl.host },
  };
  delete options.headers['authorization'];
  delete options.headers['origin'];
  delete options.headers['referer'];

  const proxyReq = http.request(options, (proxyRes) => {
    const headers = { ...proxyRes.headers };
    headers['access-control-allow-origin'] = '*';
    headers['access-control-allow-headers'] = '*';
    res.writeHead(proxyRes.statusCode, headers);
    proxyRes.pipe(res, { end: true });
  });

  proxyReq.on('error', (err) => {
    console.error(`Proxy error (${backendUrl}):`, err.message);
    res.writeHead(502);
    res.end(`Backend unreachable: ${err.message}`);
  });

  proxyReq.setTimeout(300000);
  req.pipe(proxyReq, { end: true });
}

const server = http.createServer((req, res) => {
  // CORS preflight
  if (req.method === 'OPTIONS') {
    res.writeHead(204, {
      'Access-Control-Allow-Origin': '*',
      'Access-Control-Allow-Methods': 'GET, POST, OPTIONS',
      'Access-Control-Allow-Headers': '*',
      'Access-Control-Max-Age': '86400',
    });
    return res.end();
  }

  if (!checkAuth(req, res)) return;

  // Named backend proxy: /api/<name>/* → BACKENDS[name]/*
  for (const [name, url] of Object.entries(BACKENDS)) {
    const prefix = `/api/${name}`;
    if (req.url.startsWith(prefix + '/') || req.url === prefix) {
      return proxyRequest(req, res, url, new RegExp(`^/api/${name}`));
    }
  }

  // Legacy: /api/* → default backend
  if (req.url.startsWith('/api/')) {
    return proxyRequest(req, res, DEFAULT_BACKEND, /^\/api/);
  }

  // Serve static files
  let filePath = path.join(STATIC, req.url === '/' ? 'index.html' : req.url);
  filePath = path.normalize(filePath);
  if (!filePath.startsWith(STATIC)) {
    res.writeHead(403);
    return res.end('Forbidden');
  }

  const ext = path.extname(filePath);
  const contentType = MIME[ext] || 'application/octet-stream';

  fs.readFile(filePath, (err, data) => {
    if (err) {
      res.writeHead(404);
      return res.end('Not found');
    }
    res.writeHead(200, { 'Content-Type': contentType });
    res.end(data);
  });
});

server.listen(PORT, '0.0.0.0', () => {
  console.log(`Emotion Probe Chat on port ${PORT}`);
  for (const [name, url] of Object.entries(BACKENDS)) {
    console.log(`  /api/${name}/* → ${url}`);
  }
});
