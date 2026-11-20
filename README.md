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

### Vector Spearman
Spearman correlation between the coordinates of the two vectors, where $r(\cdot)$ ranks the coordinates and $\bar{r}$ is the mean rank:
$$
\rho_{vec}(\mathbf{u},\mathbf{v}) = \cos\big(r(\mathbf{u}) - \bar{r},\; r(\mathbf{v}) - \bar{r}\big)
$$

KL and Jensen–Shannon divergence (on the softmax of the vectors) are not used: on these embeddings they rank word pairs the same way as Euclidean distance (rank correlation 0.999), so they are not separate measures.

## Vector Embeddings:

### FastText

    pip install numpy scipy pandas
    python FastText/main.py --download # or python FastText/main.py (If already downloaded)

## Word2Vec

    python Word2Vec/convert_hf_checkpoint.py --download # once: gets the Hugging Face model and converts it
    python Word2Vec/main.py

## Comparison (run after both models)

    python compare_models.py
