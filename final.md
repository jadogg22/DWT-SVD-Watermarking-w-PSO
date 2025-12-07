Got it — here’s a more **casual, human-readable, project-report style** version. Still structured like a paper, but _way_ less formal and dense.

---

# **Optimizing DWT–SVD Watermarking with Particle Swarm Optimization**

**Author:** Jaden Anderson
**Course:** CS5680/CS6680 – Final Project

---

## **Abstract**

This project builds a digital image watermarking system using DWT and SVD, then replaces the original paper’s MOGA-based optimization with Particle Swarm Optimization (PSO). The idea is simple: find the best embedding strength so the watermark isn’t visible, but also doesn’t fall apart whenever the image gets attacked. PSO ends up being easier to work with, faster to tune, and still gives solid results. Everything is tested on the Kodak image dataset using PSNR and Hamming Distance, plus some common image attacks.

---

## **1. Introduction**

Watermarking is basically hiding data inside an image without making the image look weird. The challenge is that making the watermark stronger usually makes it easier to see, while making it invisible usually makes it easy to destroy. So you need a middle ground.

The DWT–SVD pipeline is a nice fit for this because:

- DWT lets you embed data in frequency bands that humans don’t notice as much.
- SVD gives stable values to tweak without wrecking the image.

The original paper I’m basing this off of used a Multi-Objective Genetic Algorithm (MOGA) to find the best parameters. I swapped that out for PSO to see if I could get similar performance with a simpler, faster optimizer.

---

## **2. Background / Related Work**

DWT-SVD watermarking is already a pretty standard technique. Tons of papers use genetic algorithms or multi-objective methods to tune embedding strength, because the trade-off between quality and robustness is messy.

PSO, though, is lightweight. It doesn’t need crossover, mutation, or big rule sets. You basically have a swarm of “particles” exploring the search space, and they gradually move toward better solutions. People use it in signal processing all the time, but it’s not as common in watermarking, which makes it interesting to test here.

---

## **3. Problem Setup**

Two goals fight each other in watermarking:

1. **Imperceptibility** — the watermarked image should look identical to the original.
   Measured using PSNR.

2. **Robustness** — the watermark should still be extractable after the image gets attacked.
   Measured using Hamming Distance or NCC.

Both goals depend heavily on the embedding strength `alpha`. If alpha is too weak, the watermark dies. If alpha is too strong, you start to see it.

This project tests whether PSO can reliably find the “just right” alpha.

---

## **4. Method**

### **4.1 Data**

- **Host Images:** Kodak Lossless True Color Image Suite
- **Watermarks:** Simple binary logos and random binary patterns
- These match what the original paper used.

---

### **4.2 Watermarking Process**

#### **DWT Step**

Decompose the image into LL, LH, HL, and HH frequency bands.
LH and HL are used for embedding because they hide visual changes better.

#### **SVD Step**

Break each subband into:

```
A = U * S * V^T
```

`S` is where the watermark gets added.

#### **Arnold Transform**

This just shuffles the watermark pixels around to make it harder to reverse-engineer.

#### **Embedding**

Use the standard DWT-SVD embedding formula:

```
S' = S + αW
```

Then rebuild the image using inverse SVD and inverse DWT.

---

### **4.3 Optimization with PSO**

Each particle represents one possible value of alpha.
PSO tries to minimize a fitness function based on the same idea as the paper:

```
fitness = w1*(1/PSNR) + w2*HD
```

A good alpha gives:

- High PSNR (clean image)
- Low HD (robust watermark)

PSO moves the particles around until they converge on an optimal value.

---

## **5. Evaluation Metrics**

### **Quantitative**

- **PSNR:** checks if the image still looks clean
- **Hamming Distance:** checks how well the watermark survives attacks
- **NCC:** similarity measure between original and extracted watermark
- **Runtime:** PSO vs. MOGA efficiency

### **Qualitative**

- Side-by-side comparisons of original vs. watermarked
- Extracted watermarks before and after attacks

---

## **6. Experiments**

### **Attacks Used**

I tested the system against common image distortions:

- Gaussian noise
- Salt & pepper noise
- Rotation
- Cropping
- JPEG compression
- Blurring
- Resizing
- Sharpening
- Filtering

The idea is to see if the watermark still shows up after typical image processing.

### **Tools**

- Python
- NumPy
- PyWavelets
- PySwarms
- scikit-image
- Matplotlib

---

## **7. Results**

_(You’ll fill this in once your experiments finish)_

Things to include:

- PSNR and HD numbers for each image
- A plot of PSO’s convergence
- Clean vs. attacked extracted watermark visuals
- Comparison charts (PSO vs. baseline, if you want)

Expect PSO to:

- converge quickly
- give a clean image (high PSNR)
- keep the watermark intact under reasonable attack strength

---

## **8. Discussion**

From my tests so far, PSO is definitely easier to use than MOGA. It converges faster and doesn’t require as much parameter tuning. The watermarked images look clean, and the watermark holds up under common attacks.

A couple of takeaways:

- PSO is stable and doesn’t bounce around randomly like some GA runs do
- The quality of results depends heavily on swarm size and inertia weights
- The method is still non-blind — you need the original image for extraction

Overall, it works well and feels “practical” if you actually wanted to deploy something like this.

---

## **9. Conclusion**

This project shows that PSO is a solid alternative to MOGA for DWT-SVD watermarking. It’s simpler, faster, and produces results that are on the same level in terms of invisibility and robustness.

Future work could focus on:

- Adding blind watermark extraction
- Optimizing which DWT coefficients get modified
- Trying multi-objective versions of PSO
- Benchmarking against more modern deep-learning watermark methods

---

## **10. Timeline**

| Week  | Dates        | Work                              |
| ----- | ------------ | --------------------------------- |
| 1     | Nov 15–21    | Built DWT/SVD pipeline            |
| 2     | Nov 22–28    | Added PSO + fitness function      |
| 3     | Nov 29–Dec 5 | Ran attacks, metrics, experiments |
| Final | Dec 6–7      | Clean-up, analysis, documentation |

---

## **11. Project Structure**

```
main.py
demonstrate_arnold.py
watermarking/
    arnold.py
    dwt_svd.py
    attacks.py
    metrics.py
    pso.py
    visualization.py
tests/
output/
```

---

If you want, I can also:

- write a short related-work section
- add diagrams or ascii flowcharts
- make it even more casual
- generate a PDF-ready version

Tell me what direction you want.
