# presentation/tools

第3回（教師なし学習）の説明用スライドを，`assets/lecture_template.potx`（16:9）から組み立てるスクリプト群．
第3回には元になる旧デッキがないので，第1回（`../Kadai1Shouno/presentation/tools/`）のように旧デッキを載せ替えるのではなく，
テンプレートのレイアウトにスライドを一から並べる．テンプレートと `topdf.sh`, `raster.py`, `grid.py` は第1回のものと同じ．

## 使い方

```bash
python3 -m venv .venv && .venv/bin/pip install -r presentation/tools/requirements.txt
PYTHON=.venv/bin/python presentation/tools/build.sh            # -> presentation/output/FY2026_kadai3_draft.pptx
PYTHON=.venv/bin/python presentation/tools/build.sh out.pptx   # 出力先を指定
```

`build.sh` は `content.py` でスライドを作り，pptx スキルの `validate.py` で構造をチェックする
（スキルの場所が違う場合は `PPTX_SKILL=<スキルのディレクトリ>` を指定する．見つからなければチェックを飛ばす）．

## 図を作り直す（figures.py）

図は `assets/figs/` に置いてあり，`build.sh` はそれを使うだけ．ノートブックを直して図を作り直すときは次のようにする．

```bash
# torch, torchvision, scikit-learn, matplotlib が必要．データは MNIST と STL10（03 は ResNet50 の学習済み係数も）
python presentation/tools/figures.py . ./data presentation/assets/figs          # すべて
python presentation/tools/figures.py . ./data presentation/assets/figs 01 02    # 一部だけ
```

- 教材ノートブックのセルをそのまま exec して作る（`plt.show` は何もしない．device は cuda → mps → cpu の順に選ぶ）．
  セルの番号で指定しているので，ノートブックのセルを増減したら `figures.py` の番号も直す．
- 数値（ARI/NMI，累積寄与率）は `assets/figs/numbers.json` に書き出し，`content.py` が読む．
- 時間の目安（M4 Mac, MPS）：01, 05 は数秒，02 は数分（5000 次元の t-SNE），03 は数分，04 は AE と VAE を学習するので 5 分程度．

## 見た目の確認（macOS + Microsoft PowerPoint）

```bash
presentation/tools/topdf.sh "$PWD/out.pptx" "$PWD/out.pdf"     # PowerPoint で PDF に書き出し（絶対パス）
.venv/bin/python presentation/tools/raster.py out.pdf page 0.75  # page-01.png ... を作る
.venv/bin/python presentation/tools/grid.py grid.png 2 page-0[1-4].png  # 一覧画像
```

`topdf.sh` がエラー（-9074 や AppleEvent のタイムアウト）になるときは，PowerPoint にダイアログ（フォルダへのアクセス許可など）が
出ていないかを確認する．

## 注意

- 日付と提出期限は `yyyy/mm/dd` のまま．`content.py` の `DATE` か，PowerPoint で直接直す．
- 日本語版 PowerPoint で PDF に書き出すと，コード中の `\` が `¥` になる．このため 03 の `find ... -exec ln -s {} \;` は
  スライドでは同じ意味の `{} ';'` と書いている．
- 実験3-5 の線形識別のグラフの値は，M4 Mac（MPS）で 05 の事前学習（15 エポック）を回したときのもので，`content.py` に直接書いている．
  IED の GPU で取り直したら差し替える．
