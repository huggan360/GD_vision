"""Kylvarornas kategorier (engelska namn) och var bilderna till varje kategori kommer ifrån.

Varje kategori har en grupp (för översikt) och källor:
  ica   - ICA:s egna produktkategorier (från ICA:s publika katalog)
  fine  - de 140 klasserna i complete_dataset (swedish-grocery-dataset)
  off   - Open Food Facts-kategorier att fylla på med (collect_off.py)
Där en källkategori blandar flera av våra kategorier avgör produktnamnet (NAME_RULES).
Kategorier som ser likadana ut i kameran slås ihop (t.ex. laktosfri och vanlig mjölk).
"""

import re

# (kategori, grupp, ICA-kategorier, complete_dataset-klasser, Open Food Facts-kategorier)
CATEGORIES = [
    # Mejeri
    ("Milk", "Dairy", ["Mellanmjölk, laktos", "Mellanmjölk, laktosfri", "Standardmjölk, laktos", "Standardmjölk, laktosfri", "Lättmjölk, laktos",
                       "Lättmjölk, laktosfri", "Laktosfri mjölk", "Minimjölk"], ["milk"], ["en:milks"]),
    ("Flavoured milk", "Dairy", ["Smaksatt mjölk, laktosfri", "Smaksatt mjölk, laktos", "Smaksatt mjölk", "Chokladdryck"], [], ["en:flavoured-milks"]),
    ("Sour milk (filmjölk)", "Dairy", ["Filmjölk naturell", "Filmjölk smaksatt", "Laktosfri filmjölk", "Filbunke"], ["fermented_milk"], []),
    ("Natural yogurt", "Dairy", ["Naturell yoghurt", "Grekisk yoghurt", "Turkisk yoghurt"], [], ["en:greek-style-yogurts"]),
    ("Flavoured yogurt", "Dairy", ["Smaksatt yoghurt", "Laktosfri yoghurt", "Yoghurt portionsförpackning", "Barnyoghurt"], ["yogurt"], []),
    ("Drinking yogurt", "Dairy", ["Drickyoghurt", "Drickkvarg"], [], ["en:drinkable-yogurts"]),
    ("Plant-based yogurt", "Dairy", ["Mjölkfri yoghurt", "Kokosgurt"], ["plant_yogurt"], []),
    ("Quark", "Dairy", ["Kvarg smaksatt", "Laktosfri kvarg", "Kvarg naturell", "Kvarg portionsförpackning", "Yoghurtkvarg"], ["quark"], []),
    ("Protein pudding", "Dairy", ["Proteinmål, laktosfri", "Proteinmål, laktos", "Proteinmål", "Kylda mellanmål", "Kylda mellanmål & desserter"], [], []),
    ("Chilled dessert", "Dairy", ["Kylda desserter, laktos", "Kylda desserter, laktosfria", "Kyld vaniljsås", "Pudding & mousse", "Desserter", "Ostkaka",
                                 "Färskost Dessert"], ["pudding"], []),
    ("Whipping cream", "Dairy", ["Vispgrädde", "Laktosfri vispgrädde", "Mellangrädde", "Kaffegrädde"], ["cream"], ["en:creams"]),
    ("Cooking cream", "Dairy", ["Matlagningsgrädde", "Laktosfri matlagningsgrädde"], [], []),
    ("Plant-based cream", "Dairy", ["Mjölkfri grädde", "Mjölkfri fraiche"], [], []),
    ("Crème fraiche", "Dairy", ["Crème fraiche naturell", "Crème fraiche smaksatt", "Laktosfri crème fraiche"], ["creme_fraiche"], []),
    ("Sour cream (gräddfil)", "Dairy", ["Gräddfil", "Laktosfri gräddfil"], ["sour_cream"], []),
    ("Butter", "Dairy", ["Bordsask smör", "Matfett smör", "Laktosfritt smör & margarin", "Flytande smör & margarin"], ["butter"], ["en:butters"]),
    ("Herb butter", "Dairy", ["Kryddsmör"], [], []),
    ("Margarine & spread", "Dairy", ["Bordsask margarin", "Matfett margarin", "Mjölkfritt margarin", "Matfett övrigt"], ["margarine"], []),
    ("Oat drink", "Dairy", ["Havredryck"], [], ["en:oat-based-drinks"]),
    ("Soy drink", "Dairy", ["Sojadryck"], [], ["en:soy-based-drinks"]),
    ("Almond drink", "Dairy", ["Mandeldryck"], [], ["en:almond-based-drinks"]),
    ("Other plant drink", "Dairy", ["Kokosdryck", "Risdryck", "Mjölkfri dryck", "Mjölkfritt mejeri"], ["plant_milk"], []),
    ("Eggs", "Dairy", ["Ägg"], ["eggs"], ["en:eggs"]),
    # Ost
    ("Hard cheese", "Cheese", ["Hårdost", "Herrgård", "Präst & svecia", "Grevé", "Gouda & edamer", "Cheddar", "Övrig hårdost", "Övrig matost",
                               "Matlagningsost", "Matlagningsost, laktosfri", "Hamburgerost"], ["cheese"], []),
    ("Sliced cheese", "Cheese", ["Skivad ost", "Påläggsost"], [], []),
    ("Grated cheese", "Cheese", ["Riven ost"], [], ["en:grated-cheese"]),
    ("Parmesan", "Cheese", ["Italiensk hårdost"], [], ["en:parmigiano-reggiano"]),
    ("Feta cheese", "Cheese", ["Fetaost"], [], ["en:feta"]),
    ("Mozzarella", "Cheese", ["Mozzarella"], [], ["en:mozzarella"]),
    ("Halloumi", "Cheese", ["Halloumi & Grillost"], [], ["en:halloumi"]),
    ("Brie & camembert", "Cheese", ["Vitmögelost", "Dessertost", "Kittost"], [], ["en:camemberts"]),
    ("Blue cheese", "Cheese", ["Blåmögelost"], [], ["en:blue-veined-cheeses"]),
    ("Goat cheese", "Cheese", ["Get & Fårost"], [], ["en:goat-cheeses"]),
    ("Cream cheese", "Cheese", ["Färskost & cream cheese", "Färskost, laktosfri", "Färskost, laktos"], ["cream_cheese"], ["en:cream-cheeses"]),
    ("Cottage cheese", "Cheese", ["Cottage cheese naturell", "Cottage cheese smaksatt", "Laktosfri cottage cheese"], ["cottage_cheese"], []),
    ("Vegan cheese", "Cheese", ["Vegansk Ost"], [], []),
    # Kött och chark (ICA-sidorna gick inte att hämta, så bilderna kommer främst från Open Food Facts)
    ("Chicken", "Meat", ["Förberedd fågel, färsk", "Fryst kyckling färdigmat", "Frysta kycklingdelar"], ["chicken"], ["en:chicken-breasts", "en:chickens"]),
    ("Sausage", "Meat", ["Falukorv", "Prinskorv"], ["sausage"], ["en:sausages"]),
    ("Meatballs", "Meat", ["Köttbullar & färsprodukter, färska", "Köttbullar & färsprodukter", "Frysta köttbullar"], ["meatballs"], ["en:meatballs"]),
    ("Bacon", "Meat", [], ["bacon"], ["en:bacon"]),
    ("Ham & cold cuts", "Meat", [], ["ham", "processed_meat"], ["en:hams"]),
    ("Salami", "Meat", [], ["salami"], ["en:salami"]),
    ("Minced meat", "Meat", [], ["minced_meat"], ["en:ground-beef"]),
    ("Beef", "Meat", [], ["beef", "game_meat"], ["en:beef"]),
    ("Pork", "Meat", ["Färdigkryddat fläskkött"], ["pork"], ["en:pork"]),
    ("Liver pâté", "Meat", ["Pastej", "Paté"], [], ["en:liver-pates"]),
    # Fisk och skaldjur
    ("Pickled herring", "Fish", ["Inlagd sill", "Sill, Ansjovis & Potatis", "Inläggningssill", "Stekt strömming"], [], ["en:pickled-herring"]),
    ("Caviar spread", "Fish", ["Kaviar", "Lutfisk, Caviar & Röror"], [], ["en:taramasalata"]),
    ("Fish roe", "Fish", ["Färsk rom"], ["fish_roe"], []),
    ("Smoked salmon", "Fish", ["Rökt lax"], [], ["en:smoked-salmons"]),
    ("Gravlax", "Fish", ["Gravad lax"], [], []),
    ("Salmon", "Fish", ["Färsk lax", "Fryst lax"], ["salmon"], []),
    ("White fish", "Fish", ["Övrig färsk fisk", "Fryst Torsk & Vitfisk", "Färsk Torsk & Vitfisk", "Fryst torsk & vitfisk", "Färsk Rödspätta & Plattfisk",
                            "Fryst Rödspätta & Plattfisk", "Färdigkryddad fisk"], [], []),
    ("Breaded fish", "Fish", ["Panerad fisk", "Fiskpinnar", "Fiskburgare"], [], ["en:fish-fingers"]),
    ("Canned fish", "Fish", ["Tonfisk", "Sardiner & Sardeller", "Makrill", "Surströmming", "Skaldjurskonserver", "Ansjovis"], [], ["en:canned-tunas"]),
    ("Shrimp", "Fish", ["Räkor i lake", "Färska räkor", "Frysta räkor", "Rökta räkor"], ["shrimp"], []),
    ("Crayfish", "Fish", ["Färska kräftor", "Frysta kräftor", "Kräftstjärtar i lake"], ["crayfish"], []),
    ("Shrimp salad (skagen)", "Fish", ["Räksallad & Skagenröra"], [], []),
    # Grönsaker
    ("Potatoes", "Vegetables", ["Delikatesspotatis", "Fast potatis", "Mjölig potatis", "Färskpotatis", "Mandelpotatis", "Bakpotatis", "Sötpotatis"], ["potato"], []),
    ("Tomatoes", "Vegetables", ["Tomat"], ["tomato"], []),
    ("Carrots", "Vegetables", ["Morötter"], ["carrot"], []),
    ("Onion", "Vegetables", ["Gul lök", "Schalottenlök", "Övrig lök"], ["onion"], []),
    ("Red onion", "Vegetables", ["Rödlök"], [], []),
    ("Garlic", "Vegetables", ["Vitlök"], ["garlic"], []),
    ("Leek & spring onion", "Vegetables", ["Purjolök", "Salladslök"], ["leek"], []),
    ("Bell pepper", "Vegetables", ["Paprika"], ["bell_pepper"], []),
    ("Chili pepper", "Vegetables", ["Färsk chilipeppar"], [], []),
    ("Cucumber", "Vegetables", ["Gurka"], ["cucumber"], []),
    ("Zucchini", "Vegetables", ["Zucchini"], ["zucchini"], []),
    ("Aubergine", "Vegetables", ["Aubergine"], ["aubergine"], []),
    ("Broccoli", "Vegetables", ["Broccoli"], ["broccoli"], []),
    ("Cauliflower", "Vegetables", ["Blomkål"], ["cauliflower"], []),
    ("Cabbage & kale", "Vegetables", ["Vitkål", "Spetskål", "Rödkål", "Övrig kål", "Salladskål", "Brysselkål", "Grönkål", "Svartkål"], ["cabbage"], []),
    ("Lettuce & salad mix", "Vegetables", ["Salladsmix", "Övrig sallad", "Romansallad", "Isbergssallad", "Hjärtsallad", "Rucola", "Krispsallad", "Mache",
                                           "Sallad", "Groddar"], ["lettuce", "prepared_salad"], []),
    ("Spinach", "Vegetables", ["Spenat"], ["spinach"], []),
    ("Mushrooms", "Vegetables", ["Champinjoner", "Kantareller", "Portabello", "Shiitake", "Svamp", "Övrig svamp"], ["mushroom"], []),
    ("Avocado", "Vegetables", ["Avokado"], ["avocado"], []),
    ("Corn", "Vegetables", ["Majs"], ["corn"], []),
    ("Asparagus", "Vegetables", ["Sparris"], ["asparagus"], []),
    ("Fresh herbs", "Vegetables", ["Persilja", "Dill", "Basilika", "Gräslök", "Koriander", "Mynta", "Timjan", "Övriga färska kryddor", "Citronmeliss",
                                   "Rosmarin", "Dragon", "Ramslök"], ["herbs"], []),
    ("Beetroot", "Vegetables", ["Rödbetor", "Rödbeta", "Gulbetor", "Polkabetor"], ["beetroot"], []),
    ("Root vegetables", "Vegetables", ["Palsternacka", "Kålrot", "Rotselleri", "Övriga rotfrukter", "Rättika", "Jordärtskocka", "Pepparrot"], [], []),
    ("Celery", "Vegetables", ["Stjälkselleri"], ["celery"], []),
    ("Ginger", "Vegetables", ["Ingefära"], ["ginger"], []),
    ("Pumpkin", "Vegetables", ["Pumpa"], [], []),
    ("Green beans & peas", "Vegetables", ["Sockerärtor & Sugar snaps", "Haricots verts", "Övriga färska bönor"], ["peas"], []),
    # Frukt och bär
    ("Apple", "Fruit", ["Äpple"], ["apple"], []),
    ("Pear", "Fruit", ["Päron"], ["pear"], []),
    ("Banana", "Fruit", ["Banan"], ["banana"], []),
    ("Orange", "Fruit", ["Apelsin"], ["orange"], []),
    ("Mandarin", "Fruit", ["Småcitrus"], ["mandarin"], []),
    ("Lemon", "Fruit", ["Citron"], ["lemon"], []),
    ("Lime", "Fruit", ["Lime"], ["lime"], []),
    ("Grapefruit", "Fruit", ["Grapefrukt", "Övrig citrusfrukt"], ["grapefruit"], []),
    ("Grapes", "Fruit", ["Druvor"], ["grapes"], []),
    ("Strawberries", "Fruit", ["Jordgubbar"], [], []),
    ("Blueberries", "Fruit", ["Blåbär"], [], []),
    ("Other berries", "Fruit", ["Hallon", "Övriga färska bär"], ["berries"], []),
    ("Kiwi", "Fruit", ["Kiwi"], ["kiwi"], []),
    ("Melon", "Fruit", ["Sötmelon", "Vattenmelon"], ["melon"], []),
    ("Mango", "Fruit", ["Mango"], ["mango"], []),
    ("Pineapple", "Fruit", ["Ananas"], ["pineapple"], []),
    ("Peach & nectarine", "Fruit", ["Persika & nektarin"], ["peach", "nectarine"], []),
    ("Plum", "Fruit", ["Plommon"], ["plum"], []),
    ("Exotic fruit", "Fruit", ["Övrig exotisk frukt", "Fikon", "Passionsfrukt", "Papaya", "Körsbär"], ["pomegranate", "passion_fruit", "papaya"], []),
    # Drycker
    ("Orange juice", "Drinks", ["Apelsinjuice", "Nypressad Juice"], [], ["en:orange-juices"]),
    ("Apple juice", "Drinks", ["Äppeljuice"], [], ["en:apple-juices"]),
    ("Juice (other)", "Drinks", ["Juice övriga smaker", "Tropisk juice", "Juice & Fruktdryck", "Grönsaksjuice"], ["juice"], []),
    ("Fruit drink", "Drinks", ["Fruktdryck", "Stilldrink", "Måltidsdryck drickfärdig", "Måltidsdryck koncentrat"], [], []),
    ("Smoothie", "Drinks", ["Smoothie", "Smoothie & Fruktshots", "Fruktshots"], ["smoothie"], []),
    ("Soda", "Drinks", ["Liten läsk", "Stor läsk", "Multipack läsk", "Lightdryck", "Läsk"], ["soft_drink"], ["en:sodas"]),
    ("Energy drink", "Drinks", ["Energidryck", "Energi"], [], ["en:energy-drinks"]),
    ("Sports & vitamin drink", "Drinks", ["Sportdryck", "Vätskeersättning & Elektrolyter", "Vitamindryck"], ["sports_drink"], []),
    ("Tonic & mixers", "Drinks", ["Tonic", "Drinkmix"], [], []),
    ("Water", "Drinks", ["Naturellt vatten", "Multipack vatten", "Liten vatten", "Stor vatten"], ["water"], ["en:waters"]),
    ("Flavoured water", "Drinks", ["Smaksatt vatten"], [], []),
    ("Iced coffee", "Drinks", ["Iskaffe"], [], []),
    ("Iced tea", "Drinks", ["Iste & chaitemixer", "Kombucha"], [], []),
    ("Cordial (saft)", "Drinks", ["Saft", "Saft & Lightdryck", "Jordgubbssaft", "Blandsaft", "Hallonsaft", "Apelsinsaft"], [], []),
    ("Protein drink", "Drinks", ["Färdig proteindryck"], ["protein_drink"], []),
    ("Julmust & must", "Drinks", [], [], []),  # Från "Cider & must" via produktnamnet.
    # Alkohol
    ("Beer", "Alcohol", ["Öl 3,5%", "Öl 2,8%", "Folköl", "Lättöl", "Alkoholfri öl"], ["beer"], ["en:beers"]),
    ("Cider", "Alcohol", [], ["cider"], ["en:ciders"]),  # Från "Cider & must" via produktnamnet.
    ("Wine", "Alcohol", ["Vitt vin", "Rött vin", "Rosévin"], ["wine"], ["en:wines"]),
    ("Sparkling wine", "Alcohol", ["Mousserande vin"], [], ["en:sparkling-wines"]),
    ("Mulled wine (glögg)", "Alcohol", ["Glögg", "Glögg & Glöggmix"], ["mulled_wine"], []),
    # Såser
    ("Ketchup", "Sauces", ["Ketchup"], ["ketchup"], ["en:ketchup"]),
    ("Mustard", "Sauces", ["Senap"], ["mustard"], ["en:mustards"]),
    ("Mayonnaise", "Sauces", ["Majonnäs", "Dressing & majonnäs"], ["mayonnaise"], ["en:mayonnaises"]),
    ("Béarnaise sauce", "Sauces", ["Färsk bearnaise"], [], ["en:bearnaise-sauce"]),
    ("Hollandaise sauce", "Sauces", ["Färsk hollandaisesås"], [], ["en:hollandaise-sauce"]),
    ("Aioli", "Sauces", ["Färsk aioli"], [], ["en:aiolis"]),
    ("Remoulade", "Sauces", ["Färsk remoulad"], [], ["en:remoulade-sauce"]),
    ("Burger dressing", "Sauces", ["Färsk hamburgerdressing", "Hamburgerdressing"], [], []),
    ("Salad dressing", "Sauces", ["Färska dressingar", "Dressing"], [], ["en:salad-dressings"]),
    ("Dip & tzatziki", "Sauces", ["Färsk tzatziki", "Guacamole", "Dipp"], [], ["en:tzatzikis"]),
    ("Hummus", "Sauces", ["Hummus"], ["hummus"], ["en:hummus"]),
    ("Pesto", "Sauces", [], ["pesto"], ["en:pestos"]),
    ("Pasta sauce", "Sauces", ["Pastasås", "Färska pastasåser"], [], ["en:pasta-sauces"]),
    ("Gravy & meat sauce", "Sauces", ["Sås till kött", "Färsk rödvinssås", "Färsk bechamelsås"], [], []),
    ("Cold fish sauce", "Sauces", ["Sås till fisk", "Färsk citronsås", "Lax & Gravlaxsås", "Färsk gravlaxsås", "Färsk hovmästarsås"], [], []),
    ("Taco sauce & salsa", "Sauces", ["Tacosås & Salsa"], [], ["en:salsa"]),
    ("BBQ sauce", "Sauces", ["Grillsås"], [], ["en:barbecue-sauces"]),
    ("Soy sauce", "Sauces", ["Soja"], [], ["en:soy-sauces"]),
    ("Asian sauce", "Sauces", ["Kinesisk smaksättning", "Thailändsk smaksättning", "Övrig asiatisk smaksättning", "Koreansk smaksättning",
                               "Sushi & Japansk smaksättning", "Chilisås", "Sambal oelek"], [], ["en:sweet-chili-sauces"]),
    ("Other chilled sauce", "Sauces", ["Kylda såser", "Färdiga såser", "Övriga såser", "Veganska såser & Röror"], ["sauce"], []),
    ("Pickled cucumber", "Sauces", ["Inlagd gurka"], ["pickles"], ["en:pickled-cucumbers"]),
    ("Olives", "Sauces", ["Gröna oliver", "Svarta oliver"], ["olives"], ["en:olives"]),
    # Pålägg
    ("Jam & marmalade", "Spreads", ["Jordgubbssylt", "Hallonsylt", "Övrig marmelad", "Bärmarmelad", "Hjortronsylt", "Apelsinmarmelad", "Blåbärssylt",
                                    "Drottningsylt", "Övrig sylt", "Fikonmarmelad", "Lemon curd"], ["jam"], []),
    ("Lingonberry jam", "Spreads", ["Lingonsylt"], [], []),
    ("Peanut butter", "Spreads", ["Jordnötssmör"], ["peanut_butter"], ["en:peanut-butters"]),
    ("Chocolate spread", "Spreads", ["Hasselnötskräm"], [], ["en:cocoa-and-hazelnuts-spreads"]),
    ("Honey", "Spreads", ["Honung"], [], ["en:honeys"]),
    ("Sandwich spread", "Spreads", ["Övriga röror", "Vegetariskt pålägg", "Tub"], [], []),
    # Färdigmat
    ("Ready meal", "Ready meals", ["Färdiga rätter", "Portionsrätter", "Färdig gratäng", "Färsk vegetarisk färdigmat", "Vegetariska portionsrätter",
                                   "Glutenfri Färdigmat"], ["ready_meal"], []),
    ("Potato salad", "Ready meals", ["Potatissallad"], [], []),
    ("Deli salad", "Ready meals", ["Färdiga sallader", "Coleslaw", "Rödbetssallad", "Gurksallad", "Mimosasallad", "Legymsallad", "Dallassallad"], [], []),
    ("Sandwich", "Ready meals", ["Färdiga smörgåsar & smörgåstårtor", "Smörgåsar"], ["sandwich"], []),
    ("Soup", "Ready meals", ["Färsk soppa", "Fruktsoppa"], ["soup"], []),
    ("Fresh pasta", "Ready meals", ["Färsk ofylld pasta", "Övrig fylld pasta", "Ravioli", "Tortellini", "Färska lasagneplattor"], [], []),
    ("Fresh pizza", "Ready meals", ["Färsk pizza"], [], []),
    ("Pancakes", "Ready meals", ["Färska pannkakor"], [], []),
    ("Quiche & pie", "Ready meals", ["Färsk paj"], [], []),
    ("Tortillas & wraps", "Ready meals", ["Wraps", "Tortilla & Tacobröd"], [], []),
    ("Pastry dough", "Ready meals", ["Färsk pajdeg & Smördeg", "Pizzakit & Pizzadeg"], ["dough"], []),
    # Vegetariskt
    ("Tofu", "Vegetarian", ["Tofu & tempeh"], ["tofu"], ["en:tofu"]),
    ("Veggie burgers & balls", "Vegetarian", ["Vegobullar, biffar & burgare"], [], []),
    ("Veggie sausage", "Vegetarian", ["Vegokorv & Spett"], [], []),
    ("Meat substitute", "Vegetarian", ["Vegobitar, strimlor & filéer", "Vegetarisk färs", "Vegetariska schnitzlar & Nuggets", "Vegetarisk kebab & falafel"],
     ["plant_protein"], []),
    # Annat
    ("Leftovers container", "Other", [], [], []),  # Burkar och skålar med rester. Bara riktiga utklipp från kylen.
    ("Not a fridge item", "Other", ["Torkad pasta", "Ris", "Krydda, burk", "Krydda, påse", "Salt", "Olivolja", "Matolja", "Buljong", "Brygg- & kokkaffe",
                                    "Hela kaffebönor", "Kaffekapslar", "Snabbkaffe", "Svart te", "Grönt-, rött- & örtte", "Frukostflingor", "Snabbnudlar",
                                    "Bönor", "Krossade tomater", "Torr soppa", "Formpasta", "Fröer & kärnor", "Tomatpuré"],
     ["chocolate", "cookies", "bread", "candy", "coffee", "chips", "pasta", "cereal", "nuts", "tea", "oil", "puffed_cakes", "pastry", "snack_bar", "rice",
      "seeds", "flour", "spices", "dried_fruit", "cake", "ice_cream", "chewing_gum", "yeast", "snacks", "lentils", "syrup", "fries", "popcorn", "porridge",
      "baking_mix", "protein_powder", "oats", "tomato_paste", "beans", "stock"], []),
]

NAMES = [name for name, *_ in CATEGORIES]
GROUP = {name: group for name, group, *_ in CATEGORIES}
ICA_TO_CATEGORY = {ica: name for name, _, icas, _, _ in CATEGORIES for ica in icas}
ICA_TO_CATEGORY["Cider & must"] = "Julmust & must"  # Produktnamnet avgör (se category_for).
FINE_TO_CATEGORY = {fine: name for name, _, _, fines, _ in CATEGORIES for fine in fines}
OFF_TO_CATEGORY = {tag: name for name, _, _, _, tags in CATEGORIES for tag in tags}

# Källkategorier som blandar flera av våra kategorier: (källkategori, mönster i produktnamnet, vår kategori). Första träffen vinner.
NAME_RULES = [
    ("Cider & must", r"cider", "Cider"),
    ("Cider & must", r"must", "Julmust & must"),
    ("plant_milk", r"havre|oat|ikaffe", "Oat drink"),
    ("plant_milk", r"soja|soy", "Soy drink"),
    ("plant_milk", r"mandel|almond", "Almond drink"),
    ("berries", r"jordgubb|strawberr", "Strawberries"),
    ("berries", r"blåbär|blueberr", "Blueberries"),
    ("cream", r"matlagning|cooking", "Cooking cream"),
    ("cheese", r"riven|grated", "Grated cheese"),
    ("cheese", r"skivad|skivor|sliced", "Sliced cheese"),
    ("cheese", r"feta", "Feta cheese"),
    ("cheese", r"mozzarella", "Mozzarella"),
    ("cheese", r"halloumi", "Halloumi"),
    ("cheese", r"parmes|parmigiano|grana", "Parmesan"),
    ("cheese", r"brie|camembert", "Brie & camembert"),
    ("fish", r"sill|herring", "Pickled herring"),
    ("fish", r"lax|salmon", "Salmon"),
    ("fish", r"torsk|sej|kolja|cod|pollock", "White fish"),
    ("fish", r"tonfisk|makrill|sardin|tuna|mackerel", "Canned fish"),
    ("sauce", r"bearnaise|béarnaise", "Béarnaise sauce"),
    ("sauce", r"hollandaise", "Hollandaise sauce"),
    ("sauce", r"pasta|tomat", "Pasta sauce"),
    ("sauce", r"soja|soy", "Soy sauce"),
    ("sauce", r"chili|sweet chili|hoisin|teriyaki|sriracha|wok|curry", "Asian sauce"),
    ("sauce", r"bbq|grill|barbecue", "BBQ sauce"),
    ("sauce", r"salsa|taco", "Taco sauce & salsa"),
    ("sauce", r"dressing", "Salad dressing"),
]


def category_for(source_category, product_name=""):
    """Vår kategori för en ICA-kategori eller complete_dataset-klass. None = inte en vara vi har en kategori för."""
    name = (product_name or "").lower()
    for source, pattern, target in NAME_RULES:
        if source == source_category and re.search(pattern, name):
            return target
    if source_category == "Cider & must":
        return None  # Varken cider eller must i namnet: osäkert, hoppas över.
    return ICA_TO_CATEGORY.get(source_category) or FINE_TO_CATEGORY.get(source_category)


# GroceryStore Dataset (Klasson m.fl. 2019, MIT): mappnamn (finklass eller grovklass) -> vår kategori. Naturliga foton från en svensk butik.
GROCERYSTORE = {
    "Apple": "Apple", "Avocado": "Avocado", "Banana": "Banana", "Kiwi": "Kiwi", "Lemon": "Lemon", "Lime": "Lime", "Mango": "Mango", "Melon": "Melon",
    "Nectarine": "Peach & nectarine", "Peach": "Peach & nectarine", "Orange": "Orange", "Papaya": "Exotic fruit", "Passion-Fruit": "Exotic fruit",
    "Pomegranate": "Exotic fruit", "Pear": "Pear", "Pineapple": "Pineapple", "Plum": "Plum", "Red-Grapefruit": "Grapefruit", "Satsumas": "Mandarin",
    "Bravo-Apple-Juice": "Apple juice", "God-Morgon-Apple-Juice": "Apple juice", "Tropicana-Apple-Juice": "Apple juice",
    "Bravo-Orange-Juice": "Orange juice", "God-Morgon-Orange-Juice": "Orange juice", "Juice": "Juice (other)",
    "Milk": "Milk", "Oatghurt": "Plant-based yogurt", "Soyghurt": "Plant-based yogurt", "Oat-Milk": "Oat drink", "Soy-Milk": "Soy drink",
    "Sour-Cream": "Sour cream (gräddfil)", "Sour-Milk": "Sour milk (filmjölk)",
    "Arla-Natural-Mild-Low-Fat-Yoghurt": "Natural yogurt", "Arla-Natural-Yoghurt": "Natural yogurt", "Yoghurt": "Flavoured yogurt",
    "Asparagus": "Asparagus", "Aubergine": "Aubergine", "Brown-Cap-Mushroom": "Mushrooms", "Cabbage": "Cabbage & kale", "Carrots": "Carrots",
    "Cucumber": "Cucumber", "Garlic": "Garlic", "Ginger": "Ginger", "Leek": "Leek & spring onion", "Onion": "Onion", "Pepper": "Bell pepper",
    "Potato": "Potatoes", "Red-Beet": "Beetroot", "Tomato": "Tomatoes", "Zucchini": "Zucchini",
}


def grocerystore_category(path):
    """Kategori för en bild i GroceryStore-datan: finklassens mapp först, annars grovklassens."""
    parts = path.parts
    for name in reversed(parts[:-1]):
        if name in GROCERYSTORE:
            return GROCERYSTORE[name]
    return None
