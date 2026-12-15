# SnoopDog

**Un quadrupède mobile pour expérimenter la robotique autonome, de la simulation au robot réel.**

SnoopDog s’appuie sur le robot Waveshare WAVEGO Pro et sur ROS 2 Jazzy. Le projet réunit une arène simulée dans Gazebo, sa visualisation dans RViz et une interface vers le firmware constructeur. La branche [`RL`](../../tree/RL) regroupe les expériences d’apprentissage et de transfert vers le robot.

## Vue d’ensemble

```mermaid
flowchart LR
    PC["PC Ubuntu<br/>ROS 2 · Gazebo · RViz"]
    PI["Raspberry Pi<br/>Nodes ROS 2 · caméra"]
    ESP["ESP32<br/>Firmware constructeur"]
    ROBOT["Servos et capteurs"]
    PC <-->|"Wi-Fi / Ethernet"| PI
    PI <-->|"UART"| ESP
    ESP <--> ROBOT
```

En simulation, Gazebo fait évoluer le robot dans une arène et RViz affiche la carte, le robot et la caméra. Sur le robot, les drivers ROS 2 tournent sur la Raspberry Pi et le PC sert au contrôle et à la visualisation.

Les schémas détaillés sont disponibles au format Draw.io : [architecture robotique](Architecture_graph/SnoopDog_architecture_robotique.drawio) · [graphe ROS 2](Architecture_graph/SnoopDog_graphe_ROS2.drawio).

## Démarrage rapide

### Prérequis

- Ubuntu avec ROS 2 Jazzy et Gazebo, ainsi que les packages ROS–Gazebo (`ros_gz_sim`, `ros_gz_bridge`).
- Python 3 avec `colcon`, NumPy, SciPy, OpenCV avec le module ArUco, MuJoCo, PyYAML et Tkinter.
- Pour le robot réel : une Raspberry Pi équipée de l’application constructeur, de Docker et du workspace ROS 2 du projet.

Installez ces dépendances dans l’environnement de votre choix. Depuis la racine du dépôt, compilez le workspace :

```bash
./scripts/build_ros.sh
source /opt/ros/jazzy/setup.bash
source ros2_ws/install/setup.bash
```

### Simulation

```bash
ros2 launch snoopdog_bringup snoopdog.launch.py
```

Gazebo, RViz et la fenêtre de commande s’ouvrent. Cliquez dans la fenêtre de commande pour lui donner le focus :

| Touche | Action |
| --- | --- |
| ↑ / Z | Avancer |
| ↓ / S | Reculer |
| ← / Q, → / D | Tourner |
| Espace | Arrêter la commande |
| P | Couper ou rétablir la caméra simulée |

Relâcher les touches ou quitter la fenêtre de commande arrête la consigne. Pour repositionner le robot directement dans Gazebo, mettez la simulation en pause avec **Espace**, sélectionnez `snoop` dans **Entity tree**, puis utilisez **T** et les flèches de déplacement. Appuyez à nouveau sur **Espace** pour reprendre.

La scène représente une arène de **2,00 × 1,47 m**, un parcours de **1,28 × 0,70 m** et douze marqueurs ArUco. Dans RViz, le repère `map` a son origine au coin inférieur gauche du schéma : X vers la droite, Y vers le haut.

En simulation, la caméra recale la position à partir des ArUco. Entre les détections, le gyroscope simulé propage l’orientation et la commande de marche fournit une estimation provisoire du déplacement. La physique, les contacts et les capteurs restent des approximations ; la commande de marche ne mesure pas le glissement.

### Robot réel

La Raspberry exécute les drivers et le PC affiche les données dans RViz. Les commandes ci-dessous supposent que le workspace a déjà été copié et compilé sur la Raspberry et que le conteneur `snoopdog-ros:jazzy` existe.

Depuis le PC connecté au réseau du robot :

```bash
source ros2_ws/pi/snoopdog-pc-env
source ros2_ws/install/setup.bash
ssh ws@192.168.50.5 '~/snoopdog-ros2/pi/snoopdog-start'
ros2 launch snoopdog_bringup real_view.launch.py
```

Adaptez l’adresse SSH à votre connexion. Ajoutez `teleop:=true` à la commande `ros2 launch` pour ouvrir le contrôle clavier. Pour arrêter les drivers et rétablir l’application constructeur :

```bash
ssh ws@192.168.50.5 '~/snoopdog-ros2/pi/snoopdog-stop'
```

La localisation ArUco décrite plus haut est raccordée à la simulation ; elle reste à valider et à déployer sur le robot réel.

## Interfaces ROS 2

| Topic | Utilité |
| --- | --- |
| `/snoopdog/cmd_vel/manual` | Commande manuelle de déplacement |
| `/snoopdog/camera/front/image_raw` | Image de la caméra frontale |
| `/snoopdog/camera/front/camera_info` | Paramètres de la caméra |
| `/snoopdog/localization/aruco_pose` | Pose estimée par les ArUco en simulation |
| `/snoopdog/hardware/serial_rx` | Réponses série brutes du robot réel |
| `/map` | Carte de l’arène en simulation |

Sur le robot réel, les valeurs de `Twist` sélectionnent les directions de marche du firmware constructeur ; elles ne correspondent pas à des vitesses mesurées.

## Organisation du dépôt

| Dossier | Contenu |
| --- | --- |
| `ros2_ws/` | Nodes ROS 2, lancements, description du robot et scène Gazebo |
| `firmware/esp32/` | Sources du firmware constructeur |
| `simulation/`, `assets/` | Génération et ressources des modèles de simulation |
| `calibration/` | Paramètres de calibration à préserver |
| `training/`, `policies/`, `configs/` | Infrastructure d’apprentissage ; expériences complémentaires sur `RL` |
| `Architecture_graph/` | Schémas modifiables de l’architecture |

Les checkpoints (`runs/`), sauvegardes, environnements Python et fichiers de compilation sont ignorés par Git : ils doivent être conservés ou partagés séparément.

## Licence

Le projet est distribué sous la licence indiquée dans [LICENSE](LICENSE). Les sources constructeur conservent leur propre licence.
