import sys,glob
from PIL import Image, ImageDraw
files=sys.argv[3:]; out=sys.argv[1]; cols=int(sys.argv[2])
ims=[Image.open(f) for f in files]; w,h=ims[0].size
rows=(len(ims)+cols-1)//cols
g=Image.new('RGB',(cols*w,rows*(h+24)),'white'); d=ImageDraw.Draw(g)
for k,(f,im) in enumerate(zip(files,ims)):
    x,y=(k%cols)*w,(k//cols)*(h+24); g.paste(im,(x,y+24)); d.text((x+4,y+4),f.split('/')[-1],fill='black'); d.rectangle([x,y+24,x+w-1,y+24+h-1],outline='gray')
g.save(out); print(out)
