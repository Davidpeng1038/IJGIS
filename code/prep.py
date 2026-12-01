import pandas as pd, numpy as np
from config import HOUSE, SHOPS
HUB={'Taipei':(25.0478,121.5172),'Nangang':(25.0523,121.6065),'Banqiao':(25.0143,121.4637),'Taichung':(24.1091,120.6150),
'Zuoying':(22.6870,120.3076),'Hsinchu':(24.8082,121.0403),'Miaoli':(24.6058,120.8253),'Tainan':(22.9246,120.2857),
'Keelung':(25.1316,121.7384),'Yilan':(24.7546,121.7581),'Hualien':(23.9929,121.6011),'Taitung':(22.7933,121.1231),
'Pingtung':(22.6689,120.4860),'Songshan':(25.0493,121.5778),'Songzhu':(24.1801,120.7019),'Kaohsiung':(22.6394,120.3028),
'Gangshan':(22.7927,120.3008),'Yingge':(24.9545,121.3542),'Taoyuan':(25.0132,121.2149),'Changhua':(23.8743,120.5746),
'Yunlin':(23.7361,120.4165),'Chiayi':(23.4595,120.3233)}
REMOVED=['Keelung','Yilan','Hualien','Taitung','Pingtung']
def hav(lat1,lon1,lat2,lon2):
    R=6371.0088; p=np.pi/180
    a=np.sin((lat2-lat1)*p/2)**2+np.cos(lat1*p)*np.cos(lat2*p)*np.sin((lon2-lon1)*p/2)**2
    return 2*R*np.arcsin(np.sqrt(a))
def load(path=HOUSE, drop=REMOVED):
    """Clean transaction data for the study (17 station areas by default)."""
    d=pd.read_csv(path,encoding='utf-8-sig',dtype={'Floor':str})
    d['station']=d['Station Name'].str.strip().str.replace(' Station','',regex=False)
    d=d[~d.station.isin(drop)].copy()
    d['date']=pd.to_datetime(d['Transaction Date'],errors='coerce')
    d=d[(d.date>='2012-08-01')&(d.date<'2026-06-01')]
    d=d[(d['Unit Price']>=10000)&(d['Total Land Area']>0)&(d['Main Building Area']>0)]
    lat=d.station.map(lambda s:HUB[s][0]); lon=d.station.map(lambda s:HUB[s][1])
    d['dist']=hav(lat.values,lon.values,d.Latitude2.values,d.Longitude2.values)
    d=d[d.dist<=10].copy()
    d['floor']=pd.to_numeric(d.Floor.astype(str).str.split(',').str[0].str.extract(r'(-?\d+)')[0],errors='coerce')
    d['t']=d.date.dt.year+(d.date.dt.dayofyear-1)/365.25
    sh=pd.read_csv(SHOPS)
    sh['station']=sh['Station Name'].str.strip().str.replace(' Station','',regex=False)
    sh=sh.set_index('station')
    for c,n in zip(sh.columns[1:4],['cd500','cd1000','cd1500']): d[n]=d.station.map(sh[c])
    d=d.sort_values(['date']).reset_index(drop=True)
    d['y']=d['Unit Price'].astype(float)
    for c in ['City','District','station']: d[c]=d[c].astype('category')
    return d
NUM=['cd500','cd1000','cd1500','dist','t','Total Land Area','Main Building Area','floor','Bedrooms','Living Rooms','Building Age','Parking Lot']
F0=['City','District','station']+NUM
F2=['dist','t','Total Land Area','Main Building Area','floor','Bedrooms','Living Rooms','Building Age','Parking Lot']
