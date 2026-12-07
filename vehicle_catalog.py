"""Sentetik sahnede kullanılan 3D araç modelleri, VisDrone sınıf eşlemesi ve gerçek ölçüleri.

VisDrone sınıf kimlikleri (drone-yolo/common.py ile aynı):
    3 = car, 4 = van, 5 = truck, 8 = bus
`length_m`: model bu uzunluğa ölçeklenir (gerçekçi ölçek; drone irtifasından piksel boyutu doğru çıksın).
`weight`: örnekleme ağırlığı. VisDrone val'deki oran (car ≈ %83, van ≈ %12, truck ≈ %4)
kabaca korunur, kamyon biraz artırılır.

Lisanslar (README'de de var):
    assets3d/public_models/*  -> sedan/suv/pickup: Quaternius, hatchback/station: Kay (Poly Pizza, kamu malı / CC0)
                                 realistic.glb: "Car Concept", Eric Chadwick, © 2024 Darmstadt Graphics Group GmbH, CC BY 4.0
                                 (Khronos glTF Sample Assets)
    assets3d/kenney/*        -> Kenney "Car Kit" 3.1, CC0
"""
CAR, VAN, TRUCK = 3, 4, 5
NAMES = {CAR: "car", VAN: "van", TRUCK: "truck"}

_P = "assets3d/public_models/"
_K = "assets3d/kenney/Models/GLB format/"

_RAW = [
    # (ad, dosya, sınıf, uzunluk_m, ağırlık)
    ("q_sedan", _P + "sedan.glb", CAR, 4.6, 1.0),
    ("k_hatchback", _P + "hatchback.glb", CAR, 4.1, 1.0),
    ("k_station", _P + "station.glb", CAR, 4.7, 1.0),
    ("q_suv", _P + "suv.glb", CAR, 4.7, 1.0),
    ("khronos_carconcept", _P + "realistic.glb", CAR, 4.5, 1.5),
    ("kenney_sedan", _K + "sedan.glb", CAR, 4.6, 1.0),
    ("kenney_sedan_sports", _K + "sedan-sports.glb", CAR, 4.5, 0.6),
    ("kenney_suv", _K + "suv.glb", CAR, 4.8, 1.0),
    ("kenney_suv_luxury", _K + "suv-luxury.glb", CAR, 5.0, 0.8),
    ("kenney_hatchback_sports", _K + "hatchback-sports.glb", CAR, 4.2, 0.6),
    ("kenney_taxi", _K + "taxi.glb", CAR, 4.6, 0.6),
    ("kenney_police", _K + "police.glb", CAR, 4.7, 0.3),
    ("kenney_van", _K + "van.glb", VAN, 5.0, 0.8),
    ("kenney_delivery", _K + "delivery.glb", VAN, 5.5, 0.6),
    ("kenney_ambulance", _K + "ambulance.glb", VAN, 5.8, 0.2),
    ("kenney_truck", _K + "truck.glb", TRUCK, 7.5, 0.3),
    ("kenney_truck_flat", _K + "truck-flat.glb", TRUCK, 7.5, 0.25),
    ("kenney_delivery_flat", _K + "delivery-flat.glb", TRUCK, 6.5, 0.25),
    ("kenney_garbage_truck", _K + "garbage-truck.glb", TRUCK, 8.5, 0.15),
    ("kenney_firetruck", _K + "firetruck.glb", TRUCK, 9.5, 0.05),
]
# Bilerek dışarıda bırakılanlar: pickup.glb (VisDrone'da pikap car/van/truck arasında belirsiz),
# Kenney race/kart/tractor/debris (VisDrone sınıflarına karşılık gelmiyor). Otobüs modeli yok.

CATALOG = [dict(name=n, file=f, cls_id=c, cls_name=NAMES[c], length_m=L, weight=w) for n, f, c, L, w in _RAW]
