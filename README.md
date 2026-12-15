# SnoopDog

SnoopDog est un robot quadrupède basé sur le **Waveshare WAVEGO Pro**. Le projet comprend le firmware constructeur, une architecture ROS 2 Jazzy et une simulation Gazebo. Les expériences d’apprentissage et de transfert vers le robot sont regroupées sur la branche `RL`.

Les schémas sont disponibles dans [Architecture_graph](Architecture_graph/) : [architecture du robot](Architecture_graph/SnoopDog_architecture_robotique.drawio) et [graphe ROS 2](Architecture_graph/SnoopDog_graphe_ROS2.drawio).

```mermaid
flowchart LR
    PC["PC Ubuntu : développement, Gazebo, RViz"]
    PI["Raspberry Pi : application et ROS 2"]
    ESP["ESP32 : firmware constructeur"]
    CAM["Caméra frontale"]
    SERVOS["Servos des pattes"]
    PC <-->|"Wi-Fi ou Ethernet"| PI
    CAM --> PI
    PI <-->|"UART"| ESP
    ESP <--> SERVOS
```

La Raspberry traite la caméra et transmet les commandes à l’ESP32. Le PC sert au développement et à la simulation : Gazebo et RViz ne tournent pas sur la Raspberry. Certains packages ROS 2 constituent encore des bases pour de futures fonctions, notamment la localisation ArUco et la supervision complète.

## Organisation

- `firmware/esp32/` : sources du firmware constructeur ; la révision d’origine est indiquée dans `UPSTREAM_COMMIT`.
- `ros2_ws/` : packages ROS 2, description du robot, scène Gazebo et scripts pour la Raspberry.
- `simulation/`, `assets/` : modèle et outils partagés de simulation, dont les éléments utilisés par Gazebo.
- `training/`, `policies/`, `configs/` : infrastructure d’apprentissage ; les travaux expérimentaux complémentaires sont sur `RL`.
- `calibration/` : paramètres propres au robot à préserver.
- `tests/` : tests du projet.

## Installation et simulation

Sur Ubuntu, installer ROS 2 Jazzy, Gazebo et les dépendances Python du projet. Depuis la racine du dépôt, avec l’environnement Python de votre choix activé :

```bash
./scripts/build_ros.sh
source /opt/ros/jazzy/setup.bash
source ros2_ws/install/setup.bash
```

Lancer Gazebo et RViz :

```bash
ros2 launch snoopdog_bringup snoopdog.launch.py \
  backend:=gazebo gazebo_gui:=true rviz:=true
```

Une fenêtre de commande s’ouvre avec Gazebo et RViz. Clique dedans, puis maintiens les flèches ou ZQSD pour avancer, reculer et tourner. Relâcher les touches, changer de fenêtre ou appuyer sur Espace arrête la consigne. `Ctrl+C` dans le terminal ferme le bringup. La carte, la caméra et les articulations sont lancées automatiquement ; aucun `ros2 run` supplémentaire n’est nécessaire. Appuyer sur `P` pour couper ou rétablir la caméra simulée : RViz affiche une image noire pendant la coupure et la pose se propage par odométrie jusqu’au retour des ArUco. Pour lancer sans commande au clavier, ajouter `teleop:=false`.

L’arène mesure **2,00 m × 1,47 m**, conformément au schéma de référence. Elle contient les douze ArUco numérotés et le parcours de 1,28 m × 0,70 m du schéma de référence ; le robot possède une caméra frontale simulée. Les positions des marqueurs reprennent les coordonnées du schéma, dont l’origine est le coin inférieur gauche ; le repère Gazebo est centré sur l’arène. Le dictionnaire 4×4 et la hauteur des marqueurs restent à confirmer sur la piste réelle. La physique est provisoire. Le modèle articulé et sa marche sont des approximations : les paramètres des servos, de la caméra et des contacts ne sont pas encore identifiés sur le robot. La commande simulée prend en charge l’avance, le recul et la rotation ; elle ne reproduit pas encore les déplacements latéraux.

Pour déplacer directement le robot à la souris dans Gazebo : mets la simulation en pause avec **Espace**, sélectionne `snoop` dans la liste des entités, appuie sur **T**, puis tire les flèches du gizmo. Remets la simulation en marche avec **Espace**. Le robot doit rester à l’intérieur des murs. Pour le conduire en marchant, utilise la fenêtre de commande au clavier indiquée ci-dessus.

Dans RViz, la carte statique suit le schéma : origine au coin inférieur gauche, X vers la droite et Y vers le haut. Les ArUco sont affichés à leurs positions prévues. En simulation, la caméra détecte les ArUco et publie la pose estimée sur `/snoopdog/localization/aruco_pose` ; la chaîne TF `map → snoop/odom → snoop/base_link` place le robot dans la carte. Entre les détections, le gyroscope simulé propage l’orientation et la commande de marche fournit une estimation provisoire de la translation, sans mesure du glissement. L’IMU simulée est idéale : ses bruits et biais restent à identifier. Cette estimation n’est pas encore déployée sur le robot réel.

Pour commander l’avance en simulation depuis un autre terminal configuré ROS 2 :

```bash
ros2 topic pub --rate 10 /snoopdog/cmd_vel/manual geometry_msgs/msg/Twist "{linear: {x: 0.1}}"
```

Arrêter la publication avec `Ctrl+C` : le contrôleur simulé arrête la marche après expiration de la commande. Pour lancer une mission rectangulaire temporisée, ajouter `mission:=open_loop side_length:=1.28 side_width:=0.70` à la commande de lancement. Cette mission fonctionne en boucle ouverte et ne suit pas encore la ligne ni les ArUco.

## Robot réel

La Raspberry exécute les drivers série et caméra ; le PC affiche les données dans RViz. Aucun Gazebo n’est lancé.

```bash
# Sur le PC, à la racine du dépôt, après connexion au réseau du robot :
source ros2_ws/pi/snoopdog-pc-env
source ros2_ws/install/setup.bash
ssh ws@192.168.50.5 '~/snoopdog-ros2/pi/snoopdog-start'
ros2 launch snoopdog_bringup real_view.launch.py
```

Sur Ethernet, remplacer l’adresse SSH par celle de la Raspberry (adresse utilisée lors des essais : `10.42.0.225`). Ajouter `teleop:=true` pour ouvrir la commande au clavier. Le flux réel est `/snoopdog/camera/front/image_raw`, les réponses série brutes sont `/snoopdog/hardware/serial_rx` et les commandes passent par `/snoopdog/cmd_vel/manual`. Les valeurs de Twist sélectionnent des directions de marche constructeur, pas des vitesses métriques mesurées. Les réponses série ne constituent pas encore une estimation de posture ou d’odométrie. La vue réelle utilise `snoop/base_link` ; sa localisation dans `map` attend la calibration caméra et une source de pose réelle.

Fermer RViz ne coupe pas les drivers distants. Pour arrêter la stack du robot et rétablir l’application constructeur :

```bash
ssh ws@192.168.50.5 '~/snoopdog-ros2/pi/snoopdog-stop'
```

## Firmware et données

Le firmware constructeur est dans `firmware/esp32/` et se construit avec sa configuration PlatformIO. L’application sauvegardée avant les essais RL a été restaurée sur l’ESP32, avec vérification de l’écriture. Lors d’un flash, préserver LittleFS et les calibrations : ils contiennent les réglages du robot.

Les checkpoints dans `runs/`, les sauvegardes dans `backups/`, les résultats locaux, les environnements Python et les builds sont ignorés par Git. **Un push ne les transfère pas** : les conserver séparément. Les calibrations déjà suivies restent dans le dépôt.

Tests principaux :

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -q tests
```

Voir [LICENSE](LICENSE) pour la licence du dépôt ; les sources constructeur conservent leur propre licence.
