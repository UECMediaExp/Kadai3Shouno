"""説明用スライドの図を，教材ノートブックのコードを実行して作る．

usage: python figures.py REPO_DIR DATADIR OUT_DIR [step ...]
  REPO_DIR  ノートブックのあるディレクトリ
  DATADIR   MNIST, STL10 のあるディレクトリ（IED なら /usr/local/class/media/dataset）
  OUT_DIR   図の出力先（presentation/assets/figs）
  step      作る図を限定する（01 02 03 04 05．省略時はすべて）

ノートブックのセルをそのまま exec する（plt.show は何もしない）．
device は cuda → mps → cpu の順に選ぶ．03 は学習済み ResNet50 の係数が必要．
数値（ARI/NMI など）は OUT_DIR/numbers.json に書き出し，content.py が読む．
"""
import contextlib
import io
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

REPO, DATADIR, OUT = sys.argv[1:4]
STEPS = sys.argv[4:] or ['01', '02', '03', '04', '05']
os.makedirs(OUT, exist_ok=True)
NUM_PATH = os.path.join(OUT, 'numbers.json')
NUMBERS = json.load(open(NUM_PATH)) if os.path.exists(NUM_PATH) else {}
plt.show = lambda *a, **k: None
plt.rcParams.update({'font.size': 12, 'axes.titlesize': 13, 'figure.dpi': 100})
DPI = 200


def cells(nb_name):
    nb = json.load(open(os.path.join(REPO, nb_name), encoding='utf-8'))
    return [''.join(c['source']) for c in nb['cells']]


def run(src, g, quiet=True, reps=()):
    for a, b in reps:
        assert a in src, a
        src = src.replace(a, b)
    lines = ['pass' if l.lstrip().startswith(('%', '!')) else l for l in src.split('\n')]
    with contextlib.redirect_stdout(io.StringIO()) if quiet else contextlib.nullcontext():
        exec('\n'.join(lines), g)
    plt.close('all')


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=DPI, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('wrote', name, flush=True)


def device_line():
    import torch
    if torch.cuda.is_available():
        return "'cuda'"
    return "'mps'" if torch.backends.mps.is_available() else "'cpu'"


DEV_SRC = "device = 'cuda' if torch.cuda.is_available() else 'cpu'"


# ------------------------------------------------------------------ 01 K-means
def fig01():
    c = cells('01.Clustering.ipynb')
    g = {}
    for i in (2, 4, 7, 17, 19, 22):
        run(c[i], g)
    data, true_labels, K = g['data'], g['true_labels'], g['n_clusters']
    NUMBERS['01'] = {k: round(float(g[k]), 3) for k in ('ari', 'nmi', 'ari_random', 'nmi_random',
                                                        'ari_perturbed', 'nmi_perturbed')}
    cols = plt.cm.tab10(np.arange(10))

    # 教師あり（ラベル付き）と教師なし（位置だけ）
    fig, axs = plt.subplots(1, 2, figsize=(8, 4))
    axs[0].scatter(data[:, 0], data[:, 1], s=8, c=cols[true_labels]); axs[0].set_title('with labels (x, y)')
    axs[1].scatter(data[:, 0], data[:, 1], s=8, c='0.4'); axs[1].set_title('data only (x)')
    for ax in axs:
        ax.set_xticks([]); ax.set_yticks([])
    save(fig, 'f30_sup_unsup.png')

    # K-means の繰り返し（初期値をわざと偏らせて，中心が動く様子を見せる）
    rng = np.random.default_rng(3)
    cen = data[rng.choice(len(data), K, replace=False)]
    cen = cen * 0.3 + data.mean(0) * 0.7
    states = [(None, cen.copy())]
    for it in range(20):
        lab = np.argmin(((data[:, None, :] - cen[None]) ** 2).sum(-1), axis=1)
        new = np.array([data[lab == k].mean(0) for k in range(K)])
        states.append((lab, new.copy()))
        if np.allclose(new, cen):
            break
        cen = new
    show = [0, 1, 2, len(states) - 1]
    titles = ['init: scatter K centers', 'step 1', 'step 2', f'converged (step {len(states) - 1})']
    fig, axs = plt.subplots(1, 4, figsize=(16, 4.2))
    for ax, s, t in zip(axs, show, titles):
        lab, cc = states[s]
        if lab is None:
            ax.scatter(data[:, 0], data[:, 1], s=8, c='0.6')
        else:
            ax.scatter(data[:, 0], data[:, 1], s=8, c=cols[lab])
        ax.scatter(cc[:, 0], cc[:, 1], c='red', marker='x', s=180, linewidths=3)
        ax.set_title(t); ax.set_xticks([]); ax.set_yticks([])
    save(fig, 'f31_kmeans_steps.png')

    # クラスタ数の選び方
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    ks = range(1, 11)
    wcss = [KMeans(n_clusters=k, random_state=42).fit(data).inertia_ for k in ks]
    ks2 = range(2, 11)
    sil = [silhouette_score(data, KMeans(n_clusters=k, random_state=42).fit_predict(data)) for k in ks2]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    axs[0].plot(list(ks), wcss, marker='o'); axs[0].set_title('Elbow method (WCSS = inertia_)')
    axs[1].plot(list(ks2), sil, marker='o', color='C1'); axs[1].set_title('Silhouette score')
    for ax in axs:
        ax.axvline(4, color='0.5', ls='--', lw=1); ax.set_xlabel('Number of clusters k'); ax.grid(alpha=.4)
        ax.set_xticks(range(1, 11))
    save(fig, 'f31_choose_k.png')

    # ARI/NMI の比較用（正解・k-means・撹乱・ランダム）
    fig, axs = plt.subplots(1, 3, figsize=(12, 4))
    for ax, lab, t in zip(axs, [g['predicted_labels'], g['perturbed_labels'], g['random_labels']],
                          ['k-means', '10% label noise', 'random labels']):
        ax.scatter(data[:, 0], data[:, 1], s=8, c=cols[lab]); ax.set_title(t)
        ax.set_xticks([]); ax.set_yticks([])
    save(fig, 'f31_metrics_cases.png')


# ------------------------------------------------------------- 02 次元圧縮
def fig02():
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    c = cells('02.DimenstionReduction.ipynb')
    g = {}
    for i in (2, 6, 7):
        run(c[i], g)
    fig = plt.figure(figsize=(10, 4.6))
    ax0 = fig.add_subplot(1, 2, 1, projection='3d')
    d3, th = g['data_3d'], g['theta']
    ax0.scatter(d3[:, 0], d3[:, 1], d3[:, 2], c=th, s=8, cmap='viridis')
    ax0.set_title('3D spiral (a = 0.9)')
    ax1 = fig.add_subplot(1, 2, 2)
    d2 = g['data_2d']
    ax1.scatter(d2[:, 0], d2[:, 1], c=np.linspace(0, 1, len(d2)), s=8, cmap='viridis')
    ax1.set_title('PCA (2 components)'); ax1.set_aspect('equal'); ax1.grid(alpha=.4)
    save(fig, 'f32_spiral_pca.png')

    run(c[10], g)
    run(c[16], g)
    cum = np.cumsum(g['pca'].explained_variance_ratio_)
    NUMBERS['02'] = {'cum3': round(float(cum[2]), 3)}
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(np.arange(1, len(cum) + 1), cum, marker='.', ms=4)
    ax.axvline(3, color='0.5', ls='--', lw=1)
    ax.annotate(f'3 components: {cum[2]:.2f}', (3, cum[2]), (15, cum[2] - 0.15),
                arrowprops=dict(arrowstyle='->'))
    ax.set_xlabel('Number of components'); ax.set_ylabel('Cumulative explained variance ratio')
    ax.set_xscale('log'); ax.grid(alpha=.4, which='both')
    save(fig, 'f32_cumvar.png')

    synth = g['synth_data']
    idx = np.linspace(0, 1, len(synth))
    fig, axs = plt.subplots(1, 4, figsize=(16, 4.2))
    for ax, p in zip(axs, [2, 10, 30, 99]):
        z = TSNE(n_components=2, perplexity=p, random_state=0).fit_transform(synth)
        ax.scatter(z[:, 0], z[:, 1], c=idx, s=6, cmap='viridis')
        ax.set_title(f'perplexity = {p}'); ax.set_xticks([]); ax.set_yticks([])
    save(fig, 'f32_tsne_perplexity.png')

    # スイスロール: 3D / PCA / t-SNE(90)，高次元＋ノイズ: いきなり t-SNE / PCA(50) -> t-SNE
    run(c[35], g)
    X3, t = g['X_3'], g['t']
    run(c[40].split('D = 5000')[0], g)
    Xh = g['embed_high_dimension_v2'](X3, D=5000, sd=0.1)
    panels = [
        ('PCA (3D swiss roll)', PCA(n_components=2).fit_transform(X3)),
        ('t-SNE, perplexity=90 (3D)', TSNE(n_components=2, perplexity=90, random_state=0).fit_transform(X3)),
        ('t-SNE (5000-dim + noise)', TSNE(n_components=2, perplexity=90, random_state=0).fit_transform(Xh)),
        ('PCA(50) -> t-SNE (5000-dim + noise)',
         TSNE(n_components=2, perplexity=90, random_state=0).fit_transform(PCA(n_components=50).fit_transform(Xh))),
    ]
    fig = plt.figure(figsize=(20, 4.4))
    ax = fig.add_subplot(1, 5, 1, projection='3d')
    ax.scatter(X3[:, 0], X3[:, 1], X3[:, 2], c=t, s=3, cmap='viridis'); ax.set_title('swiss roll (3D)')
    for k, (title, z) in enumerate(panels):
        ax = fig.add_subplot(1, 5, k + 2)
        ax.scatter(z[:, 0], z[:, 1], c=t, s=3, cmap='viridis', alpha=.5)
        ax.set_title(title); ax.set_xticks([]); ax.set_yticks([])
    save(fig, 'f32_swiss.png')


# --------------------------------------------------------- 03 CNN の特徴
def fig03():
    c = cells('03.CNNFeature.ipynb')
    g = {'datadir': DATADIR}
    run(c[2], g)
    run(c[3], g, reps=[(DEV_SRC, 'device = ' + device_line())])
    run(c[6], g)
    for i in (8, 9, 12, 13):
        run(c[i], g)
    run(c[17].split('layers = (')[0], g)  # transform2d の定義だけ
    feats, labels = g['features'], g['labels']
    names = g['stl10'].classes
    layers = ('l1', 'l2', 'gap')
    np.random.seed(0)
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.8))
    for ax, l in zip(axs, layers):
        d = g['transform2d'](feats[l])
        ax.scatter(d[:, 0], d[:, 1], c=labels, s=3, cmap='tab10', vmin=0, vmax=9)
        ax.set_title(f'{l} ({feats[l].shape[1]}-dim) -> PCA(50) -> t-SNE'); ax.set_xticks([]); ax.set_yticks([])
    from matplotlib.lines import Line2D
    h = [Line2D([0], [0], marker='o', ls='', color=plt.cm.tab10(k), label=names[k]) for k in range(10)]
    fig.legend(handles=h, loc='lower center', ncol=10, bbox_to_anchor=(0.5, -0.02), frameon=False)
    save(fig, 'f33_layers_tsne.png')

    # 類似画像検索（'gap' の特徴で，コサイン類似度の大きい順）
    run(c[24], g)
    # ノートブックの idx=12（airplane）と，cat, ship の最初の画像
    queries, k = [12] + [int(np.where(labels == names.index(n))[0][0]) for n in ('cat', 'ship')], 6
    fig, axs = plt.subplots(len(queries), k + 1, figsize=(2 * (k + 1), 2.2 * len(queries)))
    show = lambda a, j: a.imshow(g['denormalize'](g['stl10'][j][0]).permute(1, 2, 0).numpy())
    for r, q in enumerate(queries):
        nn_idx, sims = g['find_neighbors'](feats['gap'], q, k)
        show(axs[r, 0], q); axs[r, 0].set_title('query', color='C3')
        for j, (n, s) in enumerate(zip(nn_idx, sims)):
            show(axs[r, j + 1], n); axs[r, j + 1].set_title(f'sim={s:.2f}')
        for a in axs[r]:
            a.axis('off')
    plt.tight_layout()
    save(fig, 'f33_neighbors.png')

    g['num_classes'] = len(names); g['layers'] = layers
    run(c[20], g)
    NUMBERS['03'] = {l: {'ari': round(float(g['aris'][l]), 3), 'nmi': round(float(g['nmis'][l]), 3)} for l in layers}


# ------------------------------------------------------------- 04 AE / VAE
def fig04():
    import torch
    c = cells('04.AutoEncoder.ipynb')
    g = {'datadir': DATADIR}
    run(c[3], g, reps=[(DEV_SRC, 'device = ' + device_line()),
                       ("datadir = '/usr/local/class/media/dataset'", 'datadir = ' + repr(DATADIR))])
    torch.manual_seed(0); np.random.seed(0)
    for i in (5, 8, 10, 13):
        run(c[i], g)
    enc, lab = g['encoded_data'].numpy(), g['labels'].numpy()
    ae_xy = enc.copy()
    for i in (20, 22, 23):
        run(c[i], g)
    vae_xy, vae_lab = g['encoded_data'].numpy(), g['labels'].numpy()  # shuffle するのでラベルも取り直す
    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    for ax, xy, lb, t in zip(axs, [ae_xy, vae_xy], [lab, vae_lab], ['AE: 2-dim latent', 'VAE: 2-dim latent (mu)']):
        sc = ax.scatter(xy[:, 0], xy[:, 1], c=lb, s=1, cmap='tab10', alpha=.6, vmin=-.5, vmax=9.5)
        ax.set_title(t); ax.grid(alpha=.4)
    fig.colorbar(sc, ax=axs, ticks=range(10), label='digit label')
    save(fig, 'f34_latent.png')

    # VAE: 格子状に z を選んでデコード
    vae, device = g['vae'], g['device']
    n = 12
    zs = torch.tensor([[x, y] for y in np.linspace(2.2, -2.2, n) for x in np.linspace(-2.2, 2.2, n)],
                      dtype=torch.float32, device=device)
    with torch.no_grad():
        imgs = vae.decoder(zs).view(n, n, 28, 28).cpu().numpy()
    canvas = imgs.transpose(0, 2, 1, 3).reshape(n * 28, n * 28)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(canvas, cmap='gray', extent=[-2.2, 2.2, -2.2, 2.2]); ax.set_title('VAE decoder on a grid of z')
    ax.set_xlabel('z1'); ax.set_ylabel('z2')
    save(fig, 'f34_vae_grid.png')


# ------------------------------------------------------ 05 自己教師あり
def fig05():
    import torch
    from torchvision import datasets
    c = cells('05.SelfSupervised.ipynb')
    g = {'datadir': DATADIR}
    run(c[3], g, reps=[(DEV_SRC, "device = 'cpu'")])
    run(c[4], g)
    run(c[6].split('class TwoCropsTransform')[0], g)  # train_aug の定義まで
    ds = datasets.STL10(root=DATADIR, split='train', download=False, transform=None)
    torch.manual_seed(1)
    idx = [3, 10, 25, 42]
    den = lambda x: (x * 0.5 + 0.5).clamp(0, 1).permute(1, 2, 0).numpy()
    fig, axs = plt.subplots(len(idx), 3, figsize=(6.6, 2.2 * len(idx)))
    for r, i in enumerate(idx):
        img, _ = ds[i]
        axs[r, 0].imshow(np.asarray(img))
        axs[r, 1].imshow(den(g['train_aug'](img)))
        axs[r, 2].imshow(den(g['train_aug'](img)))
        for a in axs[r]:
            a.axis('off')
    for a, t in zip(axs[0], ['original', 'view 1', 'view 2']):
        a.set_title(t)
    plt.tight_layout()
    save(fig, 'f35_aug_pairs.png')


for s in STEPS:
    {'01': fig01, '02': fig02, '03': fig03, '04': fig04, '05': fig05}[s]()
    json.dump(NUMBERS, open(NUM_PATH, 'w'), indent=1, ensure_ascii=False)
print(json.dumps(NUMBERS, ensure_ascii=False))
