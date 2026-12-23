"""第3回（教師なし学習）の説明用スライドを，16:9 テンプレートから組み立てる．

usage: python content.py TEMPLATE.potx FIG_DIR OUT.pptx

- テンプレートのレイアウト（表紙 / タイトルとコンテンツ / タイトルのみ / タイトル中央）を使う
- 図は figures.py で作ったもの（FIG_DIR），数値は FIG_DIR/numbers.json から読む
- 日付は yyyy/mm/dd のまま（教員が記入する）
- 位置と大きさの単位はインチ（スライドは 13.33 × 7.5）
"""
import copy
import io
import json
import os
import re
import sys
import zipfile

from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_MARKER_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

TEMPLATE, FIG, OUT = sys.argv[1:4]
NUM = json.load(open(os.path.join(FIG, 'numbers.json'), encoding='utf-8'))
DATE = 'yyyy/mm/dd'

# 色（テンプレートの箇条書きの青に合わせる）
BLUE = RGBColor(0x00, 0x70, 0xC0)
LIGHT = RGBColor(0xDE, 0xEB, 0xF7)
ORANGE = RGBColor(0xED, 0x7D, 0x31)
LORANGE = RGBColor(0xFB, 0xE5, 0xD6)
GRAY = RGBColor(0x59, 0x59, 0x59)
LGRAY = RGBColor(0xF2, 0xF2, 0xF2)
DARK = RGBColor(0x3B, 0x38, 0x38)  # タイトルと同じ（bg2 の 25%）
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
CODE_FONT = 'Consolas'

# コードの色分け（第1回のスライドに合わせる）
KW = {'import', 'from', 'as', 'def', 'class', 'return', 'for', 'in', 'if', 'else', 'with', 'not',
      'and', 'or', 'None', 'True', 'False', 'lambda'}
C_KW, C_STR, C_COM = RGBColor(0x00, 0x77, 0xAA), RGBColor(0xA3, 0x15, 0x15), RGBColor(0x00, 0x86, 0x3D)

L, R, CW = 0.49, 12.84, 12.35  # 本文の左端・右端・幅（テンプレートのプレースホルダーに合わせる）
TOP = 1.5                      # 本文の上端
BOTTOM = 7.05                  # 本文の下端


# ------------------------------------------------------------------ 準備
def load_template(path):
    """potx の本体の content type を pptx のものに替えて読み込む"""
    zin = zipfile.ZipFile(path)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as zout:
        for it in zin.infolist():
            d = zin.read(it.filename)
            if it.filename == '[Content_Types].xml':
                d = d.replace(b'presentationml.template.main+xml', b'presentationml.presentation.main+xml')
            zout.writestr(it, d)
    buf.seek(0)
    return Presentation(buf)


prs = load_template(TEMPLATE)
L_TITLE, L_CONTENT, L_ONLY, L_BLANK, L_CENTER = (prs.slide_layouts[i] for i in range(5))


def new_slide(layout, title=None):
    s = prs.slides.add_slide(layout)
    # スライド番号はレイアウトから写す（python-pptx は写さない）
    for ph in layout.placeholders:
        if ph.placeholder_format.type == 13:  # SLIDE_NUMBER
            s.shapes._spTree.append(copy.deepcopy(ph._element))
    if title is not None:
        set_title(s, title)
    return s


def set_title(s, title, sub=None, sub_size=24):
    tf = s.shapes.title.text_frame
    tf.text = ''
    p = tf.paragraphs[0]
    add_runs(p, title)
    if sub:
        line_break(p)
        add_runs(p, sub, size=sub_size, bold=False)


def line_break(p):
    """段落の中の改行（<a:br/>）"""
    br = etree.SubElement(p._p, qn('a:br'))
    etree.SubElement(br, qn('a:rPr'), lang='ja-JP', altLang='en-US')


def style_run(r, code=False):
    """日本語の run は lang=ja-JP（禁則処理のため），コードは en-US で東アジア文字用のフォントも Consolas に
    （そうしないと \\ が ¥ で表示される）"""
    rPr = r._r.get_or_add_rPr()
    if code:
        rPr.set('lang', 'en-US')
        r.font.name = CODE_FONT
        if all(ord(ch) < 128 for ch in r.text):
            ea = rPr.find(qn('a:ea'))
            if ea is None:
                ea = etree.SubElement(rPr, qn('a:ea'))
            ea.set('typeface', CODE_FONT)
    else:
        rPr.set('lang', 'ja-JP')
        rPr.set('altLang', 'en-US')


def add_runs(p, text, size=None, color=None, bold=None):
    """`code` は Consolas，**強調** は太字，\\n は段落内の改行"""
    for k, line in enumerate(text.split('\n')):
        if k:
            line_break(p)
        for part in re.split(r'(`[^`]+`|\*\*[^*]+\*\*)', line):
            if not part:
                continue
            r = p.add_run()
            if part.startswith('`'):
                r.text = part[1:-1]
                style_run(r, code=True)
            elif part.startswith('**'):
                r.text = part[2:-2]
                r.font.bold = True
                style_run(r)
            else:
                r.text = part
                if bold is not None:
                    r.font.bold = bold
                style_run(r)
            if size:
                r.font.size = Pt(size)
            if color is not None:
                r.font.color.rgb = color
    return p


def kinsoku(p):
    pPr = p._p.get_or_add_pPr()
    pPr.set('eaLnBrk', '1'); pPr.set('latinLnBrk', '0'); pPr.set('hangingPunct', '1')
    return pPr


def set_bullet(p, lvl=0):
    """テンプレートの本文と同じ箇条書き（Wingdings の p，青，字下げもマスターに合わせる）"""
    pPr = kinsoku(p)
    mar = [(302387, -302387), (605000, -302387)][min(lvl, 1)]
    pPr.set('marL', str(mar[0])); pPr.set('indent', str(mar[1]))
    clr = etree.SubElement(pPr, qn('a:buClr'))
    etree.SubElement(clr, qn('a:srgbClr'), val='0070C0')
    etree.SubElement(pPr, qn('a:buSzPct'), val='90000')
    etree.SubElement(pPr, qn('a:buFont'), typeface='Wingdings', pitchFamily='2', charset='2')
    etree.SubElement(pPr, qn('a:buChar'), char='p')


def fill_paragraphs(tf, items, size, sub, space, bullet=True, color=None, align=None):
    """items: 文字列（第1階層）または (文字列, 階層) のリスト"""
    tf.text = ''
    tf.word_wrap = True
    for i, it in enumerate(items):
        text, lvl = (it, 0) if isinstance(it, str) else it
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space)
        if align:
            p.alignment = align
        if bullet == 'placeholder':
            p.level = lvl
        elif bullet:
            set_bullet(p, lvl)
        else:
            kinsoku(p)
        add_runs(p, text, size=size if lvl == 0 else sub, color=color)


def body(s, items, x=None, y=None, w=None, h=None, size=22, sub=18, space=6):
    """タイトルとコンテンツのレイアウトの本文"""
    ph = [p for p in s.placeholders if p.placeholder_format.idx == 13][0]
    if x is not None:
        ph.left, ph.top, ph.width, ph.height = Inches(x), Inches(y), Inches(w), Inches(h)
    fill_paragraphs(ph.text_frame, items, size, sub, space, bullet='placeholder')
    return ph


def textbox(s, x, y, w, h, items, size=18, sub=16, bullet=True, color=None, align=None, space=6):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    fill_paragraphs(tb.text_frame, items, size, sub, space, bullet=bullet, color=color, align=align)
    return tb


def code(s, x, y, w, lines, size=15):
    """コードの枠．キーワード，文字列，コメントを色分けする．下端の y を返す"""
    h = 0.2 + len(lines) * size * 1.2 / 72
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tb.fill.solid(); tb.fill.fore_color.rgb = LGRAY
    tb.line.fill.background()
    tf = tb.text_frame
    tf.word_wrap = False
    tf.margin_left = tf.margin_right = Inches(0.15)
    tf.margin_top = tf.margin_bottom = Inches(0.08)
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        for text, color in tokenize(line) or [('', None)]:
            r = p.add_run()
            r.text = text
            style_run(r, code=color is not C_COM)
            if color is C_COM:
                r.font.name = CODE_FONT
            r.font.size = Pt(size)
            if color is not None:
                r.font.color.rgb = color
    return y + h


def tokenize(line):
    head, com = line, None
    in_str, q = False, ''
    for i, ch in enumerate(line):  # 文字列の中の # はコメントとみなさない
        if in_str:
            in_str = ch != q
        elif ch in '\'"':
            in_str, q = True, ch
        elif ch == '#':
            head, com = line[:i], line[i:]
            break
    out = []
    for tok in re.split(r"('[^']*'|\"[^\"]*\"|\b\w+\b)", head):
        if tok:
            out.append((tok, C_STR if tok[0] in '\'"' else C_KW if tok in KW else None))
    if com:
        out.append((com, C_COM))
    return out


def picture(s, name, x, y, w=None, h=None):
    """図を w × h の枠に収まる最大の大きさで置き，(左, 上, 幅, 高さ) を返す．
    写真は JPEG に，大きすぎる図は縮めてから入れる（ファイルを小さくするため）"""
    im = Image.open(os.path.join(FIG, name)).convert('RGB')
    ar = im.height / im.width
    if w is not None and h is not None:
        w, h = (w, w * ar) if w * ar <= h else (h / ar, h)
    elif w is not None:
        h = w * ar
    else:
        w = h / ar
    px = int(min(im.width, w * 220))
    if px < im.width:
        im = im.resize((px, int(px * ar)), Image.LANCZOS)
    buf = io.BytesIO()
    photo = name in ('f33_neighbors.png', 'f35_aug_pairs.png')
    im.save(buf, 'JPEG' if photo else 'PNG', **({'quality': 88} if photo else {'optimize': True}))
    buf.seek(0)
    s.shapes.add_picture(buf, Inches(x), Inches(y), Inches(w), Inches(h))
    return x, y, w, h


def box(s, x, y, w, h, text, fill=LIGHT, line=BLUE, color=DARK, size=16, bold=False,
        shape=MSO_SHAPE.ROUNDED_RECTANGLE):
    sp = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill is None:
        sp.fill.background()
    else:
        sp.fill.solid(); sp.fill.fore_color.rgb = fill
    sp.line.color.rgb = line
    sp.line.width = Pt(1.5)
    sp.shadow.inherit = False
    tf = sp.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for k in ('margin_left', 'margin_right', 'margin_top', 'margin_bottom'):
        setattr(tf, k, Inches(0.04))
    for i, t in enumerate(text.split('\n') if text else []):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        add_runs(p, t, size=size if i == 0 else max(size - 3, 11), color=color, bold=bold if i == 0 else False)
    return sp


def arrow(s, x1, y1, x2, y2, color=GRAY, width=2.0, dash=False, head=True):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color
    c.line.width = Pt(width)
    if dash:
        c.line.dash_style = 4
    if head:
        ln = c.line._get_or_add_ln()
        etree.SubElement(ln, qn('a:tailEnd'), type='triangle', w='med', len='med')
    return c


def label(s, x, y, w, h, text, size=14, color=GRAY, align=PP_ALIGN.CENTER, bold=False):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    for k in ('margin_left', 'margin_right', 'margin_top', 'margin_bottom'):
        setattr(tf, k, 0)
    p = tf.paragraphs[0]
    p.alignment = align
    kinsoku(p)
    add_runs(p, text, size=size, color=color, bold=bold)
    return tb


def table(s, x, y, rows, col_w, size=16, row_h=0.45):
    t = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(sum(col_w)),
                           Inches(row_h * len(rows))).table
    for j, cw in enumerate(col_w):
        t.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        t.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            cell = t.cell(i, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = BLUE if i == 0 else (LGRAY if i % 2 == 0 else WHITE)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = cell.margin_right = Inches(0.1)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            tf = cell.text_frame
            tf.text = ''
            tf.word_wrap = True
            kinsoku(tf.paragraphs[0])
            add_runs(tf.paragraphs[0], str(val), size=size, color=WHITE if i == 0 else DARK,
                     bold=True if i == 0 else None)
    return y + row_h * len(rows)


def divider(title, sub):
    s = new_slide(L_CENTER)
    set_title(s, title, sub=sub, sub_size=24)
    return s


def task_slide(title, tasks, hints, hint_code=None, code_w=6.6, code_size=12):
    s = new_slide(L_ONLY, title)
    tb = s.shapes.add_textbox(Inches(L), Inches(TOP), Inches(CW), Inches(2.9))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, t in enumerate(tasks):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(8)
        pPr = kinsoku(p)
        pPr.set('marL', '342900'); pPr.set('indent', '-342900')
        add_runs(p, f'{i + 1}. {t}', size=20)
    y = 4.5
    label(s, L, y, 3, 0.35, 'ヒント', size=17, color=BLUE, align=PP_ALIGN.LEFT, bold=True)
    tw = CW if hint_code is None else CW - code_w - 0.3
    textbox(s, L, y + 0.45, tw, 2.1, hints, size=16, sub=14)
    if hint_code:
        code(s, R - code_w, y + 0.5, code_w, hint_code, size=code_size)
    return s


# =================================================================== スライド
# 表紙
s = new_slide(L_TITLE)
set_title(s, 'メディア情報学実験', sub='課題３：教師なし学習', sub_size=32)
sub = [p for p in s.placeholders if p.placeholder_format.idx == 1][0]
tf = sub.text_frame
tf.text = ''
add_runs(tf.paragraphs[0], DATE)
p = tf.add_paragraph()
add_runs(p, '庄野 逸 (')
r = p.add_run(); r.text = 'shouno@uec.ac.jp'; r.hyperlink.address = 'mailto:shouno@uec.ac.jp'; style_run(r)
add_runs(p, ')')

# 課題３の概要
s = new_slide(L_CONTENT, f'課題３（{DATE} 出題）')
body(s, [
    'ラベル（教師信号）を使わずに，データの構造を取り出す手法を調べる',
    ('クラスタリング，次元圧縮，CNN の特徴表現，自己符号化器，自己教師あり学習', 1),
    '与えられた Jupyter notebook を用いて答えること',
    ('教材ノートブック（01〜05）を読んで動かし，`0N.answer.ipynb` に実験結果と考察を書く', 1),
    ('実験3-5（自己教師あり学習）は選択課題', 1),
    '各 answer ノートブックを PDF に変換して提出する',
    ('提出場所は https://mm.cs.uec.ac.jp/media/', 1),
    (f'提出期限は {DATE} とします', 1),
], size=24, sub=20, space=8)

# ノートブックの構成
s = new_slide(L_ONLY, 'ノートブックの構成')
y = table(s, L, 1.6, [
    ['実験', 'ノートブック', '内容', '道具'],
    ['3-1', '01.Clustering', 'K-means 法でクラスタリングし，ARI / NMI で評価する', 'scikit-learn'],
    ['3-2', '02.DimenstionReduction', 'PCA と t-SNE で高次元のデータを 2 次元にして眺める', 'scikit-learn'],
    ['3-3', '03.CNNFeature', '学習済み ResNet50 の中間層の特徴を，3-1，3-2 の道具で調べる', 'PyTorch（GPU）'],
    ['3-4', '04.AutoEncoder', '自己符号化器（AE, VAE）で MNIST の潜在表現を学習する', 'PyTorch（GPU）'],
    ['3-5\n（選択）', '05.SelfSupervised', 'SimSiam でラベルなしに表現を学び，線形識別で評価する', 'PyTorch（GPU）'],
], col_w=[1.05, 2.75, 6.55, 2.0], size=15, row_h=0.62)
textbox(s, L, y + 0.35, CW, 1.2, [
    '前半（3-1，3-2）で道具をそろえ，後半（3-3〜3-5）でニューラルネットの表現をその道具で調べる',
    '3-3〜3-5 は GPU が前提．IED の GPU サーバで動かす',
], size=18)

# 教師あり学習と教師なし学習
s = new_slide(L_ONLY, '教師あり学習と教師なし学習')
textbox(s, L, 1.6, 6.9, 5.2, [
    '**教師あり学習**（第1回）',
    ('入力 x と正解 y の組から，x → y の対応を学ぶ', 1),
    ('例：MNIST の画像から数字を当てる', 1),
    '**教師なし学習**（今回）',
    ('x だけから，データの構造を取り出す', 1),
    ('データの集まり → クラスタリング（3-1）', 1),
    ('広がりや近さ → 次元圧縮（3-2）', 1),
    ('表現そのもの → 自己符号化器（3-4），\n自己教師あり学習（3-5）', 1),
], size=22, sub=18, space=8)
x, y, w, h = picture(s, 'f30_sup_unsup.png', 7.6, 2.1, w=5.2)
label(s, x, y + h + 0.15, w, 0.7, '左：ラベルで色分けした場合\n右：実際に与えられるのは点の位置だけ', size=14)

# 実験環境
s = new_slide(L_ONLY, '実験環境（IED の GPU サーバ）')
textbox(s, L, TOP, CW, 2.3, [
    'データセットは共有ディレクトリのものを使う',
    ('`./data` など自分のフォルダに置くと，quota があふれて実験できなくなる', 1),
    '学習済みの係数（`.pth`）はシンボリックリンクで持ってくる（3-3）',
    '空いている GPU を `CUDA_VISIBLE_DEVICES` で指定する（`import torch` より前）',
], size=20, sub=17)
code(s, 0.85, 3.85, 11.6, [
    "import os",
    "os.environ['CUDA_VISIBLE_DEVICES'] = '3'      # 空いている GPU の番号",
    "datadir = '/usr/local/class/media/dataset'  # IED のデータセット置き場",
    "",
    "! mkdir -p ~/.cache/torch/hub/checkpoints",
    "! cd ~/.cache/torch/hub/checkpoints; find /usr/local/class/media/model/*.pth -exec ln -s {} ';'",
    "",
    "device = 'cuda' if torch.cuda.is_available() else 'cpu'",
], size=15)

# ---------------------------------------------------------------- 実験3-1
divider('実験3-1　クラスタリング', '01.Clustering.ipynb')

s = new_slide(L_ONLY, '実験3-1: K-means 法のアルゴリズム')
x, y, w, h = picture(s, 'f31_kmeans_steps.png', L + 0.2, TOP, w=CW - 0.4)
y += h + 0.25
textbox(s, L, y, 6.1, 1.3, [
    '1. クラスタ数 K を決め，K 個の中心をばらまく',
    '2. 各データを最も近い中心に割り当てる',
], size=20, bullet=False)
textbox(s, 6.75, y, 6.1, 1.3, [
    '3. 中心を，割り当てたデータの平均に動かす',
    '4. 中心が動かなくなるまで 2，3 を繰り返す',
], size=20, bullet=False)
label(s, L, y + 1.2, CW, 0.4, '× がクラスタ中心．初期値によって結果が変わることがある（`random_state` で固定する）', size=15)

s = new_slide(L_ONLY, '実験3-1: scikit-learn で実行する')
y = code(s, L + 0.1, 1.65, 6.4, [
    "from sklearn.cluster import KMeans",
    "",
    "kmeans = KMeans(n_clusters=4, random_state=0)",
    "predicted_labels = kmeans.fit_predict(data)",
    "",
    "kmeans.cluster_centers_  # クラスタ中心",
    "kmeans.inertia_          # クラスタ内凝集度 WCSS",
], size=14)
textbox(s, L, y + 0.3, 6.6, 3.0, [
    '与えるのは点の位置 `data` だけ',
    ('`true_labels`（正解）は答え合わせにだけ使う', 1),
    '返り値は各データのクラスタ番号',
    ('番号そのものに意味はない（正解の番号とずれてよい）', 1),
], size=19, sub=16)
x, y, w, h = picture(s, 'f31_choose_k.png', 7.3, 1.65, w=5.55)
textbox(s, 7.3, y + h + 0.25, 5.55, 2.5, [
    'クラスタ数 k の目安',
    ('Elbow 法：WCSS の減り方が鈍る k', 1),
    ('シルエットスコア：大きいほど良い', 1),
    ('この例ではどちらも k = 4', 1),
], size=19, sub=16)

n1 = NUM['01']
s = new_slide(L_ONLY, '実験3-1: 数値指標 ARI と NMI')
textbox(s, L, TOP, CW, 2.0, [
    '正解ラベルとクラスタ番号がどれだけ一致しているかを測る（番号の付け方には依存しない）',
    ('ARI（Adjusted Rand Index）：同じ／違うクラスの「ペア」が正しく分かれている割合．ランダムで 0，完全一致で 1', 1),
    ('NMI（Normalized Mutual Information）：相互情報量を 0〜1 に正規化．K を大きくすると高めに出やすい', 1),
], size=20, sub=17)
x, y, w, h = picture(s, 'f31_metrics_cases.png', L + 0.1, 3.55, w=8.3)
yt = table(s, 9.15, 3.75, [
    ['ラベル', 'ARI', 'NMI'],
    ['k-means', f"{n1['ari']:.2f}", f"{n1['nmi']:.2f}"],
    ['10% 撹乱', f"{n1['ari_perturbed']:.2f}", f"{n1['nmi_perturbed']:.2f}"],
    ['ランダム', f"{n1['ari_random']:.2f}", f"{n1['nmi_random']:.2f}"],
], col_w=[1.5, 1.1, 1.09], size=16, row_h=0.5)
code(s, 9.15, yt + 0.25, 3.69, [
    "from sklearn.metrics import (",
    "    adjusted_rand_score,",
    "    normalized_mutual_info_score)",
], size=11)

task_slide('実験3-1 の課題', [
    '適正なクラスタ数よりも少ない状況で k-means 法を用いた場合，クラスタの中心がどのような位置に配置されるかを図示し，その振る舞いを数値指標を用いて考察しなさい．',
    '上述とは逆に過剰なクラスタ数を与えた状況で k-means 法を用いた場合，クラスタがどのように配置されるかを図示し，その振る舞いを数値指標を用いて考察しなさい．',
    'データ生成時のばらつき（`c_std` でコントロール）を 0.5 ~ 2 程度で変化させたとき，上記と同じ解析を行い，k-means 法の振る舞いについて考察しなさい．',
], [
    '`n_clusters` を変えて図を描き，ARI / NMI を表にまとめる',
    'WCSS やシルエットスコアが k とともにどう変わるかも見てみる',
    '`c_std` を変えたら `make_blobs` でデータを作り直す',
])

# ---------------------------------------------------------------- 実験3-2
divider('実験3-2　次元圧縮', '02.DimenstionReduction.ipynb')

s = new_slide(L_ONLY, '実験3-2: 次元圧縮とは')
textbox(s, L, TOP, CW, 1.3, [
    '高次元のデータを低次元（2 次元など）に写して，眺めたり扱いやすくしたりする',
    'どの性質を保つかで手法が分かれる．今回は PCA と t-SNE を扱う',
], size=20)
y = table(s, L, 2.75, [
    ['手法', '保つもの', '性質', '主な使い方'],
    ['PCA（主成分分析）', 'データの広がり（分散）', '線形・大域的', '次元の削減，全体像の把握'],
    ['t-SNE', '近傍関係（近いか遠いか）', '非線形・局所的', '可視化（クラスタの様子）'],
    ['ISOMAP / LLE / UMAP', '測地距離／近傍の線形性／近傍グラフ', '非線形', '（今回は扱わない）'],
], col_w=[2.85, 4.4, 2.1, 3.0], size=16, row_h=0.6)
textbox(s, L, y + 0.4, CW, 0.8, [
    't-SNE の図の軸・距離・面積には意味がない．「近いか遠いか」だけを見る',
], size=19)

s = new_slide(L_ONLY, '実験3-2: PCA（主成分分析）')
x, y, w, h = picture(s, 'f32_spiral_pca.png', L, TOP, w=7.9, h=BOTTOM - TOP - 0.2)
yc = code(s, 8.55, 1.65, 4.29, [
    "from sklearn.decomposition import PCA",
    "",
    "pca = PCA(n_components=2)",
    "data_2d = pca.fit_transform(data_3d)",
], size=12)
textbox(s, 8.55, yc + 0.3, 4.29, 4.0, [
    'データが最も広がっている方向（主成分）に射影する',
    '見る角度を変えるだけで，空間は伸び縮みさせない',
    '渦巻きの開き `a` を小さくすると，見え方が大きく変わる（課題1）',
], size=18)

c3 = NUM['02']['cum3']
s = new_slide(L_ONLY, '実験3-2: 累積寄与率')
x, y, w, h = picture(s, 'f32_cumvar.png', L, TOP + 0.1, w=6.9)
textbox(s, 7.65, 1.65, 5.2, 5.2, [
    '渦巻きを 100 次元に埋め込み，ランダムに回転したデータに PCA をかける',
    '各主成分の寄与率は\n`pca.explained_variance_ratio_`',
    ('`np.cumsum` で累積すると累積寄与率', 1),
    f'最初の 3 成分で約 {round(c3 * 10)} 割 → 本質的な次元は 3 くらい',
    '累積寄与率が決めた割合（例えば 9 割）に達するまでの成分を残すのが，標準的な削り方',
], size=18, sub=15)

s = new_slide(L_ONLY, '実験3-2: t-SNE と perplexity')
x, y, w, h = picture(s, 'f32_tsne_perplexity.png', L + 0.2, TOP, w=CW - 0.4)
textbox(s, L, y + h + 0.25, CW, 2.0, [
    '近いものを近くに置くことだけを守り，全体の形は歪めてよいとする（可視化向け）',
    'perplexity は「実効的な近傍の数」．既定値は 30，5〜50 程度が推奨',
    ('値によって見え方が大きく変わり，構造がないところに構造が見えることもある', 1),
], size=19, sub=16)

s = new_slide(L_ONLY, '実験3-2: 高次元のデータには PCA → t-SNE')
x, y, w, h = picture(s, 'f32_swiss.png', L, TOP + 0.05, w=CW)
textbox(s, L, y + h + 0.3, CW, 2.4, [
    '3 次元のスイスロールなら，t-SNE（perplexity = 90）で 2 次元のシートに開ける',
    '5000 次元に埋め込んでノイズを加えると，ノイズが近傍の距離を埋もれさせ，いきなり t-SNE にかけても構造が見えない',
    'PCA で 50 次元程度に落としてノイズを削ってから t-SNE にかけると，色の並びがある程度戻る（3-3 でも使う）',
], size=18)

task_slide('実験3-2 の課題', [
    'らせん構造データの広がりパラメータ `a` の大きさを 0 ~ 1 の間で制御することによって，どの程度の広がり方 (a) があれば，PCA で，らせん構造が取り出せそうかを議論しなさい．',
    'MNIST (データ次元784) および Fashion-MNIST から1000 個のデータを取り出した上で，PCA で次元圧縮をおこない，２次元で図示しなさい．',
    '上述のMNIST/Fashion-MNISTデータを t-SNE を用いて可視化し，PCA との違いを考察しなさい．',
], [
    '`a` を変えて，PCA の図と累積寄与率を並べて比べる',
    'データは torchvision から読み込み，1 枚を 784 次元のベクトルにする',
    '点はラベルで色分けする（ラベルは色付けにだけ使う）',
], hint_code=[
    "from torchvision import datasets",
    "ds = datasets.MNIST(root=datadir, train=True, download=True)",
    "# Fashion-MNIST は datasets.FashionMNIST",
    "X = ds.data[:1000].reshape(1000, -1).numpy() / 255.0",
    "y = ds.targets[:1000].numpy()",
], code_w=7.0)

# ---------------------------------------------------------------- 実験3-3
divider('実験3-3　CNN の特徴抽出', '03.CNNFeature.ipynb')

s = new_slide(L_ONLY, '実験3-3: CNN の中間層を取り出す')
names = [('入力画像', '224×224'), ('stem', 'conv + pool'), ('layer1', '256 ch'), ('layer2', '512 ch'),
         ('layer3', '1024 ch'), ('layer4', '2048 ch'), ('avgpool', '2048'), ('fc', '1000 クラス')]
bw, gap, x0, y0 = 1.33, 0.18, 0.55, 1.6
for i, (n, d) in enumerate(names):
    tap = n in ('layer1', 'layer2', 'avgpool')
    box(s, x0 + i * (bw + gap), y0, bw, 0.85, f'{n}\n{d}', size=15, bold=True,
        fill=LORANGE if tap else LIGHT, line=ORANGE if tap else BLUE)
    if i:
        arrow(s, x0 + i * (bw + gap) - gap, y0 + 0.425, x0 + i * (bw + gap), y0 + 0.425)
for n, key in (('layer1', "'l1'"), ('layer2', "'l2'"), ('avgpool', "'gap'")):
    i = [k for k, (m, _) in enumerate(names) if m == n][0]
    cx = x0 + i * (bw + gap) + bw / 2
    arrow(s, cx, y0 + 0.85, cx, y0 + 1.3, color=ORANGE)
    label(s, cx - 0.7, y0 + 1.33, 1.4, 0.35, key, size=15, color=ORANGE, bold=True)
label(s, L, 3.4, CW, 0.4, 'ImageNet1K で学習済みの ResNet50 に STL10 の画像を入れ，途中の層の出力を特徴として取り出す',
      size=17, color=DARK)
code(s, L + 0.1, 4.0, 7.9, [
    "from torchvision.models import resnet50",
    "from torchvision.models.feature_extraction import create_feature_extractor",
    "",
    "model = resnet50(weights='DEFAULT')  # weights=None なら未学習",
    "return_nodes = {'layer1': 'l1', 'layer2': 'l2', 'avgpool': 'gap'}",
    "feature_extractor = create_feature_extractor(model, return_nodes=return_nodes)",
    "outputs = feature_extractor(inputs)  # outputs['l1'] などが取れる",
], size=12)
textbox(s, 8.75, 4.0, 4.1, 3.0, [
    '空間方向を平均してチャネル数の長さのベクトルにし，長さを 1 に正規化する',
    '画像の正規化は，事前学習に使った ImageNet1K の平均・標準偏差に合わせる',
], size=16)

n3 = NUM['03']
s = new_slide(L_ONLY, '実験3-3: 層ごとの特徴を可視化する')
x, y, w, h = picture(s, 'f33_layers_tsne.png', L + 0.3, TOP - 0.05, w=CW - 0.6)
y += h + 0.2
textbox(s, L, y, 7.4, 1.5, [
    '深い層ほど，クラスごとにまとまっていく',
    'k-means は PCA / t-SNE をかける前の元の特徴にかけ，ARI / NMI で数値でも確かめる',
], size=17)
table(s, 8.2, y, [
    ['層', 'l1', 'l2', 'gap'],
    ['ARI'] + [f"{n3[l]['ari']:.2f}" for l in ('l1', 'l2', 'gap')],
    ['NMI'] + [f"{n3[l]['nmi']:.2f}" for l in ('l1', 'l2', 'gap')],
], col_w=[1.1, 1.15, 1.15, 1.24], size=15, row_h=0.4)

s = new_slide(L_ONLY, '実験3-3: 類似画像検索')
x, y, w, h = picture(s, 'f33_neighbors.png', L, TOP + 0.05, w=8.3)
textbox(s, 9.05, 1.65, 3.8, 5.2, [
    'クエリ画像の特徴と内積（コサイン類似度）が大きい画像を，順に取り出す（k 近傍）',
    'クラスタリングでは見えにくい「何と何が似ているか」がわかる',
    '課題では，ファインチューニングの前後で同じクエリを比べる',
], size=17)
label(s, x, y + h + 0.15, w, 0.4, '`gap` の特徴で検索した例（左端がクエリ，sim はコサイン類似度）', size=14)

task_slide('実験3-3 の課題', [
    'ImageNet1k で学習済みの ResNet18 モデルに対して，上記と同様の特徴の分布の分析を行い，どの層がどのような表現を与えているかを考察しなさい．',
    'さらに STL10 で ResNet18 にファインチューニングを施し，上記の表現がどのように変化するかを考察しなさい．',
    '上記1, 2 に対して，何種類かの類似画像検索を行い，ファインチューニングの際に，どのような変化が起きているかを考察しなさい．',
], [
    '層の名前は `model.named_modules()` で確認する',
    'ファインチューニングは，最後の全結合層を 10 クラス用に付け替え，STL10 の train で学習する',
    '比較のため，未学習のモデル（`weights=None`）も試すとよい',
], hint_code=[
    "from torchvision.models import resnet18",
    "model = resnet18(weights='DEFAULT')",
    "model.fc = nn.Linear(512, 10)  # 10 クラスに付け替え",
    "# layer1: 64 ch, layer2: 128 ch, avgpool: 512",
], code_w=6.3)

# ---------------------------------------------------------------- 実験3-4
divider('実験3-4　自己符号化器', '04.AutoEncoder.ipynb')

s = new_slide(L_ONLY, '実験3-4: 自己符号化器（オートエンコーダ，AE）')
dims = [784, 128, 32, 2, 32, 128, 784]
xs = [1.4 + i * 1.75 for i in range(7)]
yc, hmax = 3.25, 2.3
for i, (xx, d) in enumerate(zip(xs, dims)):
    hh = {784: hmax, 128: 1.45, 32: 0.85, 2: 0.42}[d]
    mid = i == 3
    box(s, xx - 0.3, yc - hh / 2, 0.6, hh, '', fill=LORANGE if mid else LIGHT, line=ORANGE if mid else BLUE,
        shape=MSO_SHAPE.RECTANGLE)
    label(s, xx - 0.6, yc + hmax / 2 + 0.08, 1.2, 0.35, str(d), size=15, color=ORANGE if mid else DARK, bold=mid)
    if i:
        arrow(s, xs[i - 1] + 0.32, yc, xx - 0.32, yc)
label(s, xs[0] - 0.8, yc - hmax / 2 - 0.42, 1.6, 0.35, '入力 x', size=16, color=DARK)
label(s, xs[6] - 0.8, yc - hmax / 2 - 0.42, 1.6, 0.35, '出力 x̂', size=16, color=DARK)
label(s, xs[3] - 1.0, yc - 0.7, 2.0, 0.35, '潜在表現 z', size=16, color=ORANGE, bold=True)
label(s, xs[0] + 0.4, 1.55, xs[3] - xs[0] - 0.8, 0.35, 'エンコーダ（符号化器）', size=16, color=BLUE, bold=True)
label(s, xs[3] + 0.4, 1.55, xs[6] - xs[3] - 0.8, 0.35, 'デコーダ（復号器）', size=16, color=BLUE, bold=True)
textbox(s, L, 5.1, 7.3, 1.9, [
    '入力と同じものを出力するように学習する（正解は入力自身）',
    '真ん中を 2 次元に絞ると，データに合わせた次元圧縮になる',
    '出力は [0, 1] なので，最後に `Sigmoid()` を通す',
], size=16)
code(s, 8.0, 5.2, 4.84, [
    "encoded, decoded = model(x)",
    "loss = criterion(decoded, x)  # nn.MSELoss()",
], size=12)

s = new_slide(L_ONLY, '実験3-4: 潜在空間を見る')
x, y, w, h = picture(s, 'f34_latent.png', L, TOP, w=8.5, h=BOTTOM - TOP - 0.1)
textbox(s, 9.25, 1.65, 3.6, 5.2, [
    'MNIST（6 万枚）を 2 次元の潜在空間に写し，数字のラベルで色分けした',
    'AE：数字ごとに筋状に伸び，原点の近くでは混ざる',
    'VAE：原点のまわりの正規分布にまとまるように学習する（次のスライド）',
], size=17)

s = new_slide(L_ONLY, '実験3-4: 変分自己符号化器（VAE）')
yv = 1.85
box(s, 0.5, yv, 1.1, 0.8, 'x', size=18, bold=True)
box(s, 2.0, yv, 1.7, 0.8, 'エンコーダ', size=16)
box(s, 4.15, yv - 0.4, 1.3, 0.6, 'μ', size=18, bold=True, fill=LORANGE, line=ORANGE)
box(s, 4.15, yv + 0.6, 1.3, 0.6, 'log σ²', size=16, bold=True, fill=LORANGE, line=ORANGE)
box(s, 5.95, yv, 2.3, 0.8, 'z = μ + σ ε\nε ~ N(0, I)', size=17, bold=True, fill=LORANGE, line=ORANGE)
box(s, 8.65, yv, 1.6, 0.8, 'デコーダ', size=16)
box(s, 10.65, yv, 1.1, 0.8, 'x̂', size=18, bold=True)
for a, b in ((1.6, 2.0), (8.25, 8.65), (10.25, 10.65)):
    arrow(s, a, yv + 0.4, b, yv + 0.4)
arrow(s, 3.7, yv + 0.4, 4.15, yv - 0.1); arrow(s, 3.7, yv + 0.4, 4.15, yv + 0.9)
arrow(s, 5.45, yv - 0.1, 5.95, yv + 0.4); arrow(s, 5.45, yv + 0.9, 5.95, yv + 0.4)
textbox(s, L, 3.3, 8.1, 3.7, [
    'エンコーダは，潜在変数の分布（正規分布の平均と対数分散）を出す',
    'リパラメトリゼーショントリック：乱数 ε を外に出して z = μ + σε と書くと，サンプリングを含んだまま μ, log σ² に勾配を流せる',
    '損失 = 再構成誤差（BCE）＋ KL ダイバージェンス',
    ('KL の項が，各入力の分布を N(0, I) に近づける', 1),
    '学習後は N(0, I) から z を選んでデコーダに入れると，新しいパターンを生成できる（右図）',
], size=16, sub=14)
picture(s, 'f34_vae_grid.png', 8.95, 3.15, w=3.9, h=3.85)

task_slide('実験3-4 の課題', [
    'AE, VAE から得られた潜在空間表現に k-means 法を施し，どのようなクラスタが得られるかを図示しなさい．',
    'AE, VAE の構成に畳み込み演算を入れた場合，潜在空間がどのようになるかを図示しなさい．',
    '`Fashion-MNIST` と `CIFAR10` の潜在空間表現がどのようになるかを図示しなさい．',
], [
    'k-means は `encoded_data`（2 次元）にかけ，正解ラベルと ARI / NMI で比べる',
    '畳み込みでは画像を 784 次元に平らにせず，1×28×28 のまま入れる',
    'CIFAR10 は 3×32×32 = 3072 次元のカラー画像',
], hint_code=[
    "nn.Conv2d(1, 16, 3, stride=2, padding=1)           # 28 -> 14",
    "nn.ConvTranspose2d(16, 1, 4, stride=2, padding=1)  # 14 -> 28",
    "from torchvision.datasets import FashionMNIST, CIFAR10",
], code_w=6.9)

# ---------------------------------------------------------------- 実験3-5
divider('実験3-5　自己教師あり学習（選択）', '05.SelfSupervised.ipynb')

s = new_slide(L_ONLY, '実験3-5: 自己教師あり学習の考え方')
x, y, w, h = picture(s, 'f35_aug_pairs.png', 0, TOP - 0.05, h=BOTTOM - TOP + 0.05)
pic_x = R - w
list(s.shapes)[-1].left = Inches(pic_x)
textbox(s, L, 1.6, pic_x - L - 0.3, 5.3, [
    '同じ画像から作った 2 つのデータ拡張は，似た表現になるべき',
    ('ラベルの代わりに「同じ画像かどうか」を手がかりにする', 1),
    'データ拡張が学習のかぎ',
    ('`RandomResizedCrop`（切り抜き）', 1),
    ('`ColorJitter`（色），`RandomGrayscale`（白黒）', 1),
    ('`RandomHorizontalFlip`（左右反転）', 1),
    'STL10 のラベルなし画像（unlabeled）から 2 万枚を使って学習する',
    '今回は SimSiam の簡易版を使う（負例を使わない方法）',
], size=20, sub=16, space=8)

s = new_slide(L_ONLY, '実験3-5: SimSiam の構成')
r1, r2, bh = 1.75, 3.25, 0.7
box(s, 0.5, (r1 + r2) / 2, 1.2, bh, '画像 x', size=16, bold=True)
for y, k in ((r1, '1'), (r2, '2')):
    box(s, 2.15, y, 1.45, bh, f'拡張 x{k}', size=16)
    box(s, 4.0, y, 1.7, bh, 'backbone', size=16, bold=True)
    box(s, 6.1, y, 1.7, bh, 'projector', size=16, bold=True)
    box(s, 8.2, y, 0.8, bh, f'z{k}', size=17, bold=True, fill=WHITE)
    arrow(s, 1.7, (r1 + r2) / 2 + bh / 2, 2.15, y + bh / 2)
    for a, b in ((3.6, 4.0), (5.7, 6.1), (7.8, 8.2)):
        arrow(s, a, y + bh / 2, b, y + bh / 2)
box(s, 9.4, r1, 1.6, bh, 'predictor', size=16, bold=True)
box(s, 11.4, r1, 0.8, bh, 'p1', size=17, bold=True, fill=WHITE)
arrow(s, 9.0, r1 + bh / 2, 9.4, r1 + bh / 2); arrow(s, 11.0, r1 + bh / 2, 11.4, r1 + bh / 2)
box(s, 10.3, r2, 2.5, bh, '損失 −cos(p1, z2)', size=16, bold=True, fill=LGRAY, line=GRAY)
arrow(s, 11.8, r1 + bh, 11.8, r2)
arrow(s, 9.0, r2 + bh / 2, 10.3, r2 + bh / 2, color=ORANGE, dash=True)
label(s, 8.85, r2 + bh + 0.05, 1.9, 0.35, 'stop-gradient', size=14, color=ORANGE, bold=True)
for xx in (4.85, 6.95):
    arrow(s, xx, r1 + bh, xx, r2, color=BLUE, dash=True, head=False)
label(s, 4.85, r1 + bh + 0.22, 2.1, 0.35, '重みを共有', size=14, color=BLUE, bold=True)
textbox(s, L, 4.6, CW, 2.4, [
    '2 系統で backbone と projector を共有し，片方だけ predictor を通す\n（役割を入れ替えた −cos(p2, z1) との平均を損失にする）',
    'z 側の勾配を切る（`detach`）．両方から勾配を流すと，どんな入力にも同じ表現を出す解に崩壊する',
    '学習が終わったら backbone だけを取り出して使う',
], size=18)

s = new_slide(L_ONLY, '実験3-5: 線形識別で評価する')
textbox(s, L, 1.6, 6.0, 5.3, [
    'backbone を固定（freeze）し，特徴の上に線形層だけを学習する（線形プローブ）',
    ('線形層の前に `BatchNorm1d(affine=False)` を置き，特徴の大きさをそろえる', 1),
    'ラベル付きの学習データを 1%〜100% に変えて，テスト精度を比べる',
    '比較の基準は，ランダムに初期化したままの backbone',
    'SimSiam の方が高く，学習データが少ないほど差が大きい',
], size=18, sub=15, space=8)
cd = CategoryChartData()
cd.categories = ['1%', '5%', '10%', '30%', '100%']
cd.add_series('ランダム初期値', (0.252, 0.367, 0.404, 0.474, 0.547))
cd.add_series('SimSiam', (0.343, 0.458, 0.494, 0.552, 0.602))
gf = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(6.8), Inches(1.5), Inches(6.05), Inches(4.6), cd)
ch = gf.chart
ch.has_legend = True
ch.legend.position = XL_LEGEND_POSITION.BOTTOM
ch.legend.include_in_layout = False
ch.legend.font.size = Pt(14)
va, ca = ch.value_axis, ch.category_axis
va.minimum_scale, va.maximum_scale, va.major_unit = 0.2, 0.7, 0.1
va.tick_labels.number_format = '0%'
va.tick_labels.number_format_is_linked = False
va.major_gridlines.format.line.color.rgb = RGBColor(0xD9, 0xD9, 0xD9)
va.format.line.fill.background()
for ax, t in ((ca, 'ラベル付き学習データの割合'), (va, 'テスト精度')):
    ax.tick_labels.font.size = Pt(13)
    ax.has_title = True
    ax.axis_title.text_frame.text = t
    run = ax.axis_title.text_frame.paragraphs[0].runs[0]
    run.font.size = Pt(13); run.font.bold = False
for ser, col in zip(ch.plots[0].series, (RGBColor(0xA5, 0xA5, 0xA5), BLUE)):
    ser.format.line.color.rgb = col
    ser.format.line.width = Pt(2.5)
    ser.smooth = False
    ser.marker.style = XL_MARKER_STYLE.CIRCLE
    ser.marker.size = 8
    ser.marker.format.fill.solid(); ser.marker.format.fill.fore_color.rgb = col
    ser.marker.format.line.color.rgb = col
label(s, 6.8, 6.2, 6.05, 0.7, 'M4 Mac（MPS）で 15 エポック事前学習したときの一例．\nseed を変えると 1〜2 ポイント変わる', size=13)

task_slide('実験3-5 の課題（選択）', [
    '自己教師あり学習では，様々なデータ拡張（`RandomResizedCrop / ColorJitter / Grayscale`） を `transform` として与えています．各データ拡張一つを消した実験を行い，どのデータ拡張が効くかを調べなさい．',
    '自己教師あり学習によって得られた `STL10` の特徴表現を，PCA や t-SNE を用いて図示し，各クラスのデータが構造を持つかどうかを考察しなさい．',
], [
    '`train_aug` から 1 つ除いた変換でデータローダを作り直し，事前学習からやり直す（IED で 1 回 5 分程度）',
    '同じ設定でも seed で 1〜2 ポイント変わる．差がそれより大きいかを見る',
    '課題2 は 3-3 と同じ手順（特徴 → PCA → t-SNE）',
], hint_code=[
    "loader = make_ssl_loader(aug)  # aug: 1 つ除いた変換",
    "model, losses = pretrain_simsiam(loader, seed=0)",
    "acc = linear_probe_accuracy(model.backbone,",
    "                            train_lbl, test_lbl, ratio=1.0)",
], code_w=6.6)

# ---------------------------------------------------------------- 提出
s = new_slide(L_CONTENT, '提出について')
body(s, [
    '`01.answer.ipynb`〜`05.answer.ipynb` に，実験のコード・結果・考察を書く',
    ('図や表には，何を変えた結果なのかがわかるように説明を付ける', 1),
    ('考察では，結果の数値や図を根拠にして書く', 1),
    'それぞれ PDF に変換して提出する',
    ('提出場所は https://mm.cs.uec.ac.jp/media/', 1),
    (f'提出期限は {DATE}', 1),
    'GPU を使い終わったら，“Running” タブで不要なカーネルを止める',
], size=24, sub=20, space=8)

prs.save(OUT)
print('wrote', OUT, len(prs.slides), 'slides')
