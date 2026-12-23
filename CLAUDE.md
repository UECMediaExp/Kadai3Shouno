# メディア情報学実験（第3回：教師なし学習）

## このリポジトリ

大学3年生向け学生実験（全5回）の第3回の教材．
学生は教材ノートブックを読み，`0N.answer.ipynb` に実験結果と考察を書いて PDF で提出する．
FY2026 版の作業は `FY2026` ブランチで行う（`main` は 2025 年度版）．

## 実行環境

- ノートブックは IED（共有の GPU サーバ）の GPU 上で動かすことが前提．講義は1回分．
- 実行時エラーかどうかは IED＋GPU で判断する．`datadir = '/usr/local/class/media/dataset'`，学習済み係数の
  シンボリックリンク，`CUDA_VISIBLE_DEVICES` の指定は IED 向けの意図した設定で，ローカル（mac，CPU の devcontainer）で
  動かないことはエラーとして扱わない．
- 実行時間は IED の GPU で見積もり，講義1回分に収まるかを気にする．
- ローカルでは実行できないので，出力の取り直しや動作確認は教員が IED で行う．

## ファイル

| ファイル | 役割 |
| --- | --- |
| `00.EnvCheck.ipynb` | 環境確認（GPU の有無など） |
| `01.Clustering.ipynb` | k-means によるクラスタリング |
| `02.DimenstionReduction.ipynb` | 次元削減（ファイル名の綴りは Dimenstion） |
| `03.CNNFeature.ipynb` | CNN 特徴のクラスタリング（ResNet50 + STL10） |
| `04.AutoEncoder.ipynb` | 自己符号化器・変分自己符号化器 |
| `05.SelfSupervised.ipynb` | 自己教師あり学習（SimSiam，選択課題） |
| `01.answer.ipynb`〜`05.answer.ipynb` | 学生が記入する提出用ノートブック |
| `data/` | MNIST, STL10 のダウンロード先（git に入れない） |
| `misc/`, `noisesample.ipynb` | 教員の作業用．学生向けではない [要確認] |

- README のファイル名は FY2026 で実物に合わせた．食い違いが出たら README の方を直す．
  ファイル名の変更は学生への配布物に影響するので，勝手にしない．

## 教材の約束（第1回 Kadai1Shouno の FY2026 修正で決めたこと）

- フレームワークは PyTorch に統一する．Keras は obsolete．
  `model.add`，`model.predict`，`'sgd'`/`'adam'` の文字列指定，`epochs` 引数などの名残は，
  `nn.Module` のサブクラス，`model(x)`，`torch.optim.SGD`/`Adam`，`num_epoch` に直す．
- デバイスは `device = 'cuda' if torch.cuda.is_available() else 'cpu'` で選ぶ．
  GPU がない環境でわざとエラーを出して確認させる演出は第1回で済んでいるので，ここでは行わない [要確認]．
- `%%time` などのセルマジックはセルの1行目に置く（コメントより前）．
- Markdown の display math は `$$` を前後の独立した行に書く．1行に `$$...$$` と書くと VS Code の KaTeX がエラーになることがある．`$` は必ず対にする．
- 記号や関数の説明は第1回とそろえる（例: `nn.Linear(入力数, 出力数)`，損失関数の和は括弧で囲む）．
- 教材ノートブックと answer ノートブックで，指示やコードが食い違わないようにする．

## ノートブックの編集

- JSON は `indent=1, ensure_ascii=False`，末尾に改行を付けて書き戻す（元の書式と一致し，差分が最小になる）．
- 置換は「セル番号＋置換前の文字列」で指定し，その文字列がちょうど1回現れることを確かめてから行う．
- 出力はクリアしてコミットする．ただし 04.AutoEncoder の出力は残す [要確認]．
- 編集後は全コードセルの構文を確認する（`%` のマジックと `!` のシェル行を除いて `ast.parse`）．
- ローカルの python3 には torch が入っていないことがある．実行で確認できなかった場合は，そう報告する．

## 作業の進め方

- まず全ノートブックを読み，問題点を次の3つに分けて報告する．修正はカテゴリごとに了承を得てから行う．
  - A: 実行時エラー
  - B: 説明の誤り
  - C: 表示崩れ・誤字
- 教育上の意図がある記述（わざと失敗させる箇所など）は，誤りに見えても確認してから直す．
- コミットと push は頼まれたときだけ行う．コミットメッセージは日本語．

## 説明用スライド（作る場合）

- 第1回の `../Kadai1Shouno/presentation/tools/` の仕組みを流用する（16:9 テンプレート `lecture_template.potx`）．
  `content.py` はスライドごとの修正なので，第3回用に書き直す．
- 日付は `yyyy/mm/dd`，TA は空欄にしておく（教員が記入する）．
- 見た目は PowerPoint で PDF に書き出して確認する（`topdf.sh`）．
