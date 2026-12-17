<<<<<<< HEAD
# LoomSight Lab

Local textile inspection development app. The Express backend and Vite frontend
run together on one port; there is no separate Vite proxy to configure.

## Requirements

- Node.js 20.19+ (or 22.12+) and npm
- Python 3.12 with the project virtual environment for dataset tools

## Start the application on Windows

From the project root in PowerShell:

```powershell
npm run dev
```

Open **http://127.0.0.1:3000** in your browser. Do not use `0.0.0.0` as the
browser address. The same server provides the frontend and `/api/*` endpoints.
The API health check is http://127.0.0.1:3000/api/health.

The server defaults to loopback for local development. `HOST` and `PORT` can
be set in a local `.env` file when needed. Model administration is available
from loopback by default; configure `LOOMSIGHT_MODEL_ADMIN_TOKEN` before
exposing the server beyond this computer. `LOOMSIGHT_DATA_DIR` optionally
changes where application session and upload data are stored.

`npm run lint` runs the TypeScript check. `npm run build` creates the Vite
production frontend in `dist/`.

## Model and dataset status

Loaded ONNX models and their class mappings are shown in the Models panel.
Loading or running a model on one image does not establish accuracy. Textile
defect model readiness depends on human-reviewed annotations and independent
evaluation. Material labels are experimental visual categories, not verified
fibre-composition results.

Localization training is gated to a completed reviewed dataset version. The
training script requires `--data` pointing to an exported dataset and the
explicit `--approve-reviewed-dataset` flag. It writes a uniquely named
candidate checkpoint under `ml/checkpoints/`; it does not evaluate the
independent test split, export ONNX, or replace an active model. Keep the test
split for a separate, approved evaluation.
=======
# mini-loomsight-lab-1-
mini-loomsight-lab (1)
>>>>>>> v2/main
