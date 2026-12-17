# gga-agent

Workspace for the Kaggle [Generalist Gaming Agent](https://www.kaggle.com/competitions/generalist-gaming-agent) competition.

## Structure

- `notebooks/basic-baseline/`: Basic end-to-end Gemma 4 31B baseline notebook (`gga-basic-baseline.ipynb` + `kernel-metadata.json`).

## Workflow

```bash
# 1. Push notebook to Kaggle (runs offline on NvidiaRtxPro6000)
kaggle kernels push -p notebooks/basic-baseline --accelerator NvidiaRtxPro6000

# 2. Check run status & logs
kaggle kernels status nguyendanglong0708/gga-basic-baseline
kaggle kernels logs nguyendanglong0708/gga-basic-baseline

# 3. Submit finished version to competition
kaggle competitions submit -c generalist-gaming-agent \
  -k nguyendanglong0708/gga-basic-baseline -v 1 -f submission.parquet \
  -m "Basic Gemma 4 31B baseline"

# 4. Check submission status / Public LB score
kaggle competitions submissions -c generalist-gaming-agent
```
