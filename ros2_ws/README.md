# ROS 2 Jazzy — pont provisoire

Le paquet `snoop_bringup` publie depuis le modèle MuJoCo provisoire `joint_states`, `imu/data_raw` et `diagnostics` ; il ne possède aucun accès série, commande, armement ou politique réelle. Les positions des articulations représentent les angles moteurs signés relatifs aux offsets stock et l'orientation IMU n'est pas renseignée. Les masses, cinématique et repères du modèle ne sont pas encore validés physiquement.

```bash
cd ~/Documents/GitHub/snoop_dog-team-repo
source /home/adembch/venvs/robotics/bin/activate
./scripts/build_ros.sh
source /opt/ros/jazzy/setup.bash
source ros2_ws/install/setup.bash
ros2 launch snoop_bringup simulation.launch.py namespace:=snoop
```

Lancer explicitement `colcon` avec le Python actif est nécessaire ici : la commande système `colcon` seule utilise `/usr/bin/python3` et génère un nœud qui ne trouve pas les dépendances de `robotics`. Après une reconstruction avec le mauvais interpréteur, relancer la construction ci-dessus pour régénérer le script d'entrée.

Pour le test local, depuis la racine du dépôt avec les mêmes environnements sourcés :

```bash
ROS_LOCALHOST_ONLY=1 python scripts/smoke_ros.py
```

La conversion du temps MCU et les cadres IMU réels ne sont pas implémentés. Aucun odom ou TF fictif n'est publié. Le paquet n'est qu'une première étape ; pas de bringup matériel ni de navigation.

L'URDF `snoop_description` est généré par `python -m simulation.export_urdf`. Le pont publie aussi les huit articulations passives provenant du solveur MuJoCo pour la visualisation ; URDF reste un arbre et ne ferme pas lui-même les quatre boucles. Les frames sont préfixées par le namespace. Vérification du lancement et de l'arbre TF : `ROS_LOCALHOST_ONLY=1 python scripts/smoke_ros_launch.py` après build et source de l'overlay.

Pour la scène Gazebo avec caméra frontale et marqueurs ArUco, utiliser `ros2 launch snoop_bringup arena.launch.py`. Le pilote matériel ROS 2 reste à concevoir pour le firmware constructeur.
