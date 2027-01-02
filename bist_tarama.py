"""BIST Tarama: streamlit run bist_tarama.py"""
import pandas as pd
import streamlit as st
import yfinance as yf

# Başlangıç listesi; kenar çubuğundan değiştirilebilir.
HISSELER = """AKBNK ALARK ARCLK ASELS ASTOR BIMAS BRSAN CCOLA DOAS DOHOL EKGYO ENJSA ENKAI
EREGL FROTO GARAN GUBRF HALKB HEKTS ISCTR KCHOL KONTR KRDMD MAVI MGROS ODAS OYAKC PETKM
PGSUS SAHOL SASA SISE TAVHL TCELL THYAO TOASO TTKOM TUPRS ULKER VAKBN YKBNK
BTC-USD ETH-USD BNB-USD SOL-USD XRP-USD ADA-USD DOGE-USD AVAX-USD"""

def tam(k):
    """Kriptoda tire var (BTC-USD); BIST kodlarına .IS eklenir."""
    return k if "-" in k else f"{k}.IS"


st.set_page_config(page_title="BIST Tarama", layout="wide")


@st.cache_data(ttl=900, show_spinner="Veriler indiriliyor...")
def indir(kodlar):
    return yf.download(list(kodlar), period="2y", interval="1d", group_by="ticker",
                       auto_adjust=True, progress=False)


def gostergeler(df):
    d = df.dropna().copy()
    c = d["Close"]
    for n in (20, 50, 200):
        d[f"SMA{n}"] = c.rolling(n).mean()
    fark = c.diff()
    art = fark.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    az = (-fark.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    d["RSI"] = 100 - 100 / (1 + art / az)
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    d["MACD"] = macd
    d["SINYAL"] = macd.ewm(span=9, adjust=False).mean()
    d["HACIM20"] = d["Volume"].rolling(20).mean()
    return d


def kesti(a, b, gun=3):
    """a, b'yi son 'gun' mum içinde yukarı kesti ve hâlâ üstünde mi?"""
    ust = a > b
    yeni = ust & ~ust.shift(1, fill_value=True)
    return bool(ust.iloc[-1] and yeni.tail(gun).any())


def ikili_dip(d):
    """Son 60 mumda birbirine yakın iki dip ve boyun çizgisinin kırılması."""
    p = d.tail(60).reset_index(drop=True)
    low, close = p["Low"], p["Close"]
    i = low.iloc[:40].idxmin()
    j = low.iloc[i + 10:].idxmin()
    if abs(low[j] / low[i] - 1) > 0.03:
        return False
    boyun = p["High"].iloc[i:j + 1].max()
    yeni_kirilim = (close.iloc[j:-3] <= boyun).all()
    return bool(boyun > low[i] * 1.07 and close.iloc[-1] > boyun and yeni_kirilim)


def sinyaller(d):
    s, o = d.iloc[-1], d.iloc[-2]
    govde = abs(s.Close - s.Open)
    alt = min(s.Close, s.Open) - s.Low
    ust = s.High - max(s.Close, s.Open)
    dusus = o.Close < d.Close.iloc[-7]
    bulunan = {
        "Golden Cross (50/200)": (kesti(d.SMA50, d.SMA200, 5), 3),
        "Fiyat SMA20'yi yukarı kesti": (kesti(d.Close, d.SMA20), 1),
        "SMA20 > SMA50, fiyat üstünde": (s.Close > s.SMA20 > s.SMA50, 1),
        "MACD al kesişimi": (kesti(d.MACD, d.SINYAL), 2),
        "RSI 30'dan dönüş": (kesti(d.RSI, pd.Series(30, index=d.index)), 2),
        "20 günlük direnç kırılımı": (s.Close > d.High.iloc[-21:-1].max(), 2),
        "Hacim artışlı yükseliş": (s.Volume > 1.5 * s.HACIM20 and s.Close > o.Close, 1),
        "İkili dip": (ikili_dip(d), 3),
        "Yutan boğa": (dusus and o.Close < o.Open and s.Close > s.Open
                       and s.Close >= o.Open and s.Open <= o.Close, 2),
        "Çekiç": (dusus and govde > 0 and alt > 2 * govde and ust < govde, 1),
    }
    return {ad: puan for ad, (var, puan) in bulunan.items() if var}


def sat_sinyalleri(d):
    s = d.iloc[-1]
    bulunan = {
        "MACD aşağı kesti": (kesti(d.SINYAL, d.MACD), 2),
        "Fiyat SMA20 altına indi": (kesti(d.SMA20, d.Close), 1),
        "Death Cross (50/200)": (kesti(d.SMA200, d.SMA50, 5), 3),
        "RSI 70 altına döndü": (kesti(pd.Series(70, index=d.index), d.RSI), 1),
        "20 günlük destek kırıldı": (s.Close < d.Low.iloc[-21:-1].min(), 2),
    }
    return {ad: puan for ad, (var, puan) in bulunan.items() if var}


st.title("BIST Tarama ve Analiz")
with st.sidebar:
    metin = st.text_area("Hisse ve kripto kodları", HISSELER, height=250)
    esik = st.slider("Al tablosu için en az puan", 1, 10, 4)
    rsi_ust = st.slider("En yüksek RSI (aşırı alım filtresi)", 50, 100, 70)
    portfoy_metni = st.text_area("Portföyüm (her satır: KOD ALIŞ STOP)",
                                 placeholder="THYAO 280 265")
    if st.button("Verileri yenile"):
        st.cache_data.clear()

kodlar = sorted({k.upper().removesuffix(".IS") for k in metin.replace(",", " ").split()})
portfoy = []
for satir in portfoy_metni.upper().splitlines():
    if not satir.strip():
        continue
    try:
        kod, alis, stop = satir.replace(",", ".").split()
        alis, stop = float(alis), float(stop)
        if not 0 < stop < alis:
            raise ValueError
        portfoy.append((kod.removesuffix(".IS"), alis, stop))
    except ValueError:
        st.sidebar.warning(f"Okunamadı (stop alıştan küçük olmalı): {satir}")

veri = indir(tuple(tam(k) for k in sorted(set(kodlar) | {p[0] for p in portfoy})) + ("XU100.IS",))


def al(sembol):
    try:
        return gostergeler(veri[sembol])
    except KeyError:
        return pd.DataFrame()


endeks = al("XU100.IS")
if len(endeks) > 200:
    s, o = endeks.iloc[-1], endeks.iloc[-2]
    trend = ("Yükseliş" if s.Close > s.SMA50 > s.SMA200 else
             "Düşüş" if s.Close < s.SMA50 < s.SMA200 else "Kararsız")
    a, b, c = st.columns(3)
    a.metric("BIST 100", f"{s.Close:,.0f}", f"{(s.Close / o.Close - 1) * 100:.2f}%")
    b.metric("Trend", trend)
    c.metric("RSI (14)", f"{s.RSI:.0f}")
    st.line_chart(endeks[["Close", "SMA50", "SMA200"]].tail(250))
else:
    st.warning("Endeks verisi alınamadı.")

satirlar, eksik = [], []
for k in kodlar:
    d = al(tam(k))
    if len(d) < 210:
        eksik.append(k)
        continue
    s, bulunan = d.iloc[-1], sinyaller(d)
    satis = sat_sinyalleri(d)
    stop = d.Low.tail(10).min()
    if sum(satis.values()) >= 2:
        karar = "SAT"
    elif sum(bulunan.values()) >= esik and s.RSI <= rsi_ust:
        karar = "AL"
    else:
        karar = "BEKLE"
    satirlar.append({
        "Sinyal": karar,
        "Hedef (2R)": float(f"{s.Close + 2 * (s.Close - stop):.6g}"),
        "Satış nedenleri": ", ".join(satis),
        "Hisse": k, "Tarih": d.index[-1].date(), "Fiyat": float(f"{s.Close:.6g}"),
        "Günlük %": round((s.Close / d.Close.iloc[-2] - 1) * 100, 2),
        "RSI": round(s.RSI, 1), "Puan": sum(bulunan.values()),
        "Zarar kes (10g dip)": float(f"{d.Low.tail(10).min():.6g}"),
        "Sinyaller": ", ".join(bulunan),
    })

if not satirlar:
    st.error("Hiç veri alınamadı. İnternet bağlantınızı ve kodları kontrol edin.")
    st.stop()

tablo = pd.DataFrame(satirlar).sort_values("Puan", ascending=False)
kripto = tablo.Hisse.str.contains("-")
for sekme, ad, grup in zip(st.tabs(["BIST", "Kripto"]), ("bist", "kripto"),
                           (tablo[~kripto], tablo[kripto])):
    with sekme:
        al_t = grup[grup.Sinyal == "AL"]
        al_t = al_t[["Hisse", "Tarih", "Fiyat", "Günlük %", "RSI", "Puan",
                     "Zarar kes (10g dip)", "Hedef (2R)", "Sinyaller"]]
        st.subheader(f"Al tablosu ({len(al_t)})")
        st.dataframe(al_t, hide_index=True, width="stretch")
        st.download_button("CSV indir (Excel)",
                           al_t.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"),
                           f"al_{ad}.csv", key=ad)

        sat_t = grup[grup.Sinyal == "SAT"]
        sat_t = sat_t[["Hisse", "Tarih", "Fiyat", "Günlük %", "RSI", "Satış nedenleri"]]
        st.subheader(f"Sat tablosu ({len(sat_t)})")
        st.dataframe(sat_t, hide_index=True, width="stretch")

        with st.expander("Tümü"):
            st.dataframe(grup[["Hisse", "Sinyal", "Fiyat", "Günlük %", "RSI", "Puan",
                               "Sinyaller", "Satış nedenleri"]],
                         hide_index=True, width="stretch")

if portfoy:
    st.subheader("Portföyüm")
    durumlar = []
    for kod, alis, stop in portfoy:
        d = al(tam(kod))
        if len(d) < 210:
            st.warning(f"{kod}: veri yetersiz")
            continue
        fiyat, hedef = d.Close.iloc[-1], alis + 2 * (alis - stop)
        if fiyat <= stop:
            durum = "SAT: stop"
        elif fiyat >= hedef:
            durum = "HEDEF: kâr al"
        elif sum(sat_sinyalleri(d).values()) >= 2:
            durum = "SAT sinyali"
        else:
            durum = "TUT"
        durumlar.append({"Hisse": kod, "Durum": durum, "Alış": alis, "Fiyat": float(f"{fiyat:.6g}"),
                         "Stop": stop, "Hedef": float(f"{hedef:.6g}"),
                         "Kâr/Zarar %": round((fiyat / alis - 1) * 100, 2)})
    st.dataframe(pd.DataFrame(durumlar), hide_index=True, width="stretch")

st.subheader("Hisse grafiği")
secim = st.selectbox("Hisse", tablo.Hisse)
st.line_chart(al(tam(secim))[["Close", "SMA20", "SMA50", "SMA200"]].tail(250))

if eksik:
    st.caption("Verisi eksik veya yetersiz: " + ", ".join(eksik))
st.caption("Veriler Yahoo Finance kaynaklıdır, gecikmeli veya hatalı olabilir. Yatırım tavsiyesi değildir.")
