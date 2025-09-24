## 1. Check Python Version

Check your version with:
```bash
$ python --version
```
or  
```bash
$ python3 --version
```

## 2. Setup virtual environment

```bash
$ chmod +x setup.sh
$ ./setup.sh
```

## 3. Train the Model
Example:
```bash
python main.py --algo swinjscc --train_flag True --channel_type AWGN --lr 0.0001 --out-e 200

```
Notes:

--algo swinjscc → specifies the algorithm to use (SwinJSCC).

--train_flag True → enables training mode.

--channel_type AWGN → sets the channel type to Additive White Gaussian Noise.

--lr 0.0001 → learning rate.

--out-e 200 → number of output epochs (training runs for 200 epochs).
The trained model will be saved in: out/checkpoints/
---

## 4. Test the Model
Example:
```bash
python3 test_cifar.py
```

## 5. Deactivate the virtual environment
```bash
deactivate
```

---
