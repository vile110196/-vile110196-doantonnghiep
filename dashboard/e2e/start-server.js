const { spawn } = require('node:child_process');
const fs = require('node:fs');
const path = require('node:path');

const root = path.resolve(__dirname, '../..');
const pythonInVenv = process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python';
const virtualenv = [root, path.dirname(root)]
  .map(parent => path.join(parent, '.venv', pythonInVenv))
  .find(file => fs.existsSync(file));
const python = process.env.CDTN_TEST_PYTHON || virtualenv || 'python';
const server = spawn(python, ['-m', 'cdtn.api', '--port', '8775'], {
  cwd: root,
  stdio: 'inherit',
});

server.once('error', error => {
  console.error(error.message);
  process.exitCode = 1;
});
server.once('exit', code => {
  process.exitCode = code ?? 1;
});
for (const signal of ['SIGINT', 'SIGTERM']) {
  process.on(signal, () => server.kill(signal));
}
