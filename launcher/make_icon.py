"""Draws motion.ico (a crank with connecting rod and slider). Needed only to change the icon: python launcher/make_icon.py"""
import os
from PIL import Image, ImageDraw

S = 1024; im = Image.new("RGBA", (S, S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
def dot(p, r, c): d.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=c)
def rod(a, b, w, c): d.line([a, b], fill=c, width=w); dot(a, w // 2, c); dot(b, w // 2, c)
d.rounded_rectangle([16, 16, S - 16, S - 16], 190, fill="#1f3a4d"); O, P, Q = (330, 610), (450, 330), (770, 610)
dot(O, 235, "#3f7fa3"); dot(O, 165, "#1f3a4d"); d.rounded_rectangle([640, 500, 900, 720], 40, fill="#e8eef2"); d.rounded_rectangle([110, 770, 914, 830], 30, fill="#8fb3c7")
rod(P, Q, 88, "#ff9d2e"); rod(O, P, 110, "#ffd400"); [dot(p, 34, "#1f3a4d") for p in (O, P, Q)]
im.save(os.path.join(os.path.dirname(os.path.abspath(__file__)), "motion.ico"), sizes=[(k, k) for k in (16, 24, 32, 48, 64, 128, 256)]); im.resize((256, 256)).save("_shots/icon.png")
