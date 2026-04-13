# Sharded PoW++ Simulation

## How to Run

```bash
cd sim
go build -o sim.exe .
./sim ../results

cd ../analysis
pip install -r requirements.txt
python plot.py ../results/results.json ../results
```
