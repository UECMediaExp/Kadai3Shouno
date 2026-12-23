import sys, pypdfium2 as pdfium
from PIL import Image
pdf=pdfium.PdfDocument(sys.argv[1]); prefix=sys.argv[2]; scale=float(sys.argv[3]) if len(sys.argv)>3 else 1.0
pages=[int(x) for x in sys.argv[4].split(',')] if len(sys.argv)>4 else range(1,len(pdf)+1)
for i in pages:
    img=pdf[i-1].render(scale=scale).to_pil(); img.save(f"{prefix}-{i:02d}.png")
print(len(pdf),"pages")
