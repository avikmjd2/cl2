# Hindi
## Dataset:
### Hindi WordSim-353
Official GitHub link provided in the paper: https://github.com/ruvimals/Dataset-Hindi-WordSim353/tree/main

Official paper link: https://www.researchgate.net/publication/350899965_A_dataset_to_evaluate_Hindi_Word_Embeddings?

### Hin-RG63
Official GitHub link: https://github.com/ashwinivd/similarity_hindi/

Official paper link: https://aclanthology.org/2021.vardial-1.7.pdf

### IIT Bombay in-house dataset

Official paper link: https://www.cse.iitb.ac.in/~sudha/publications/ICON/icon15-multi-word.pdf?

## Similarity Methods:

### Cosine Similarity
$$
\cos(\mathbf{u},\mathbf{v}) = \frac{\mathbf{u}\cdot\mathbf{v}}{\|\mathbf{u}\|\,\|\mathbf{v}\|} = \frac{\sum_{i=1}^{n} u_i v_i}{\sqrt{\sum_{i=1}^{n} u_i^2}\,\sqrt{\sum_{i=1}^{n} v_i^2}}
$$

### Euclidean Distance
$$
d_E(\mathbf{u},\mathbf{v}) = \sqrt{\sum_{i=1}^{n} (u_i - v_i)^2}
$$

### Manhattan Distance 
$$
d_M(\mathbf{u},\mathbf{v}) = \sum_{i=1}^{n} |u_i - v_i|
$$

### Dot Product
$$
\mathbf{u}\cdot\mathbf{v} = \sum_{i=1}^{n} u_i v_i
$$

### Kullback–Leibler (KL) Divergence
$$
D_{KL}(P\,\|\,Q) = \sum_{i=1}^{n} p_i \log\frac{p_i}{q_i}
$$

where $P$ and $Q$ are probability distributions obtained from the embeddings, e.g. via softmax:

$$
p_i = \frac{e^{u_i}}{\sum_{j=1}^{n} e^{u_j}}, \qquad q_i = \frac{e^{v_i}}{\sum_{j=1}^{n} e^{v_j}}
$$

### Jensen–Shannon (JS) Divergence
$$
D_{JS}(P\,\|\,Q) = \frac{1}{2} D_{KL}(P\,\|\,M) + \frac{1}{2} D_{KL}(Q\,\|\,M), \qquad M = \frac{1}{2}(P + Q)
$$

## Vector Embeddings:

### FastText

    pip install numpy scipy
    python FastText/main.py --download