"""Small presentation helpers for the railway website layout."""
import base64
from functools import lru_cache
from urllib.parse import urlencode
import streamlit as st
from config import ROOT

NAV_LABELS = {"Overview": "Home", "Image Inspection": "Inspect", "Inspection History": "Records",
              "Review Queue": "Review", "Analytics": "Analytics"}


def icon(name, size=24):
    paths = {
        "rail": '<rect x="5" y="3" width="14" height="14" rx="4"/><path d="M5 10h14M9 3v7m6-7v7M8 17l-3 4m11-4 3 4M7 20h10"/><path d="M8 14h1m6 0h1"/>',
        "scan": '<path d="M8 3H3v5m13-5h5v5M3 16v5h5m13-5v5h-5M7 12h10M12 7v10"/>',
        "file": '<path d="M14 2H5v20h14V7zM14 2v6h5M8 12h8m-8 4h8"/>',
        "clock": '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l4 2"/>',
        "chart": '<path d="M4 3v17h17M8 16v-5m5 5V6m5 10V9"/>',
        "shield": '<path d="M12 2l8 3v6c0 5-4 8-8 11-4-3-8-6-8-11V5zM8 12l3 3 5-6"/>',
        "arrow": '<path d="M5 12h14m-5-5 5 5-5 5"/>',
    }
    return f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{paths[name]}</svg>'


def page_url(page):
    return "?" + urlencode({"page": page})


@lru_cache(maxsize=4)
def photo(name):
    data = (ROOT / "assets" / name).read_bytes()
    return "data:image/jpeg;base64," + base64.b64encode(data).decode()


def apply_styles():
    st.markdown("<style>" + (ROOT / "assets/style.css").read_text() + "</style>", unsafe_allow_html=True)


def brand():
    st.markdown(f'<a class="brand" href="{page_url("Overview")}" target="_self"><span class="brand-seal">{icon("rail", 27)}</span><span><b>RailGuard</b><small>TRACK INSPECTION ASSISTANCE</small></span></a>', unsafe_allow_html=True)


def hero():
    st.markdown(f'''<section class="rail-hero" style="background-image:linear-gradient(90deg,rgba(5,15,31,.64),rgba(5,15,31,.40)),url('{photo("railway-hero.jpg")}')"><div class="hero-content"><h1>RAILGUARD</h1><p>Inspect<span>|</span>Review<span>|</span>Maintain</p></div></section>''', unsafe_allow_html=True)


def footer():
    st.markdown(
        f'<div class="safety-strip">{icon("shield",20)}<span>Visual inspection assistance. '
        'Every prediction requires human review.</span></div>'
        '<footer class="rail-footer"><div class="footer-bottom">'
        f'<span>RailGuard</span><a href="{page_url("About Project")}" target="_self">Model details</a>'
        '<span>Photography by Unsplash</span></div></footer>',
        unsafe_allow_html=True,
    )
