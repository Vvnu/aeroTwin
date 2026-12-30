import { useEffect, useRef } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { createBladeGeometry } from './bladeGeometry'
import { applyVertexColors, fakeField } from './colorMap'
import { createSensorGroup, disposeSensorGroup } from './SensorMarkers'

const HOME_POSITION = new THREE.Vector3(5, 4, 7)
const HOME_TARGET = new THREE.Vector3(0.3, 3, 0)

export default function Blade3D({
  wireframe = false,
  resetKey = 0,
  values = null,
  min = 0,
  max = 1,
  sensorPositions = null,
  showSensors = true,
}) {
  const mountRef = useRef(null)
  const materialRef = useRef(null)
  const cameraRef = useRef(null)
  const controlsRef = useRef(null)
  const geometryRef = useRef(null)
  const sceneRef = useRef(null)
  const sensorGroupRef = useRef(null)

  // Build the scene once
  useEffect(() => {
    const mount = mountRef.current

    const scene = new THREE.Scene()
    scene.background = new THREE.Color(0x050505)

    const camera = new THREE.PerspectiveCamera(45, mount.clientWidth / mount.clientHeight, 0.1, 100)
    camera.position.copy(HOME_POSITION)

    const renderer = new THREE.WebGLRenderer({ antialias: true })
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
    renderer.setSize(mount.clientWidth, mount.clientHeight)
    mount.appendChild(renderer.domElement)

    // Mouse rotation, zoom and pan
    const controls = new OrbitControls(camera, renderer.domElement)
    controls.enableDamping = true
    controls.target.copy(HOME_TARGET)
    controls.update()

    // Lights
    scene.add(new THREE.AmbientLight(0xffffff, 0.45))
    const keyLight = new THREE.DirectionalLight(0xffffff, 2.2)
    keyLight.position.set(5, 8, 6)
    scene.add(keyLight)
    const fillLight = new THREE.DirectionalLight(0xd4d4d8, 1.0)
    fillLight.position.set(-6, 3, -4)
    scene.add(fillLight)

    // Floor grid and blade
    scene.add(new THREE.GridHelper(12, 24, 0x2a2a2a, 0x161616))

    const geometry = createBladeGeometry()
    applyVertexColors(geometry, fakeField(geometry))
    geometryRef.current = geometry
    sceneRef.current = scene
    const material = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      vertexColors: true,
      metalness: 0.3,
      roughness: 0.45,
      side: THREE.DoubleSide,
    })
    scene.add(new THREE.Mesh(geometry, material))

    let frameId
    const animate = () => {
      frameId = requestAnimationFrame(animate)
      controls.update()
      renderer.render(scene, camera)
    }
    animate()

    const onResize = () => {
      camera.aspect = mount.clientWidth / mount.clientHeight
      camera.updateProjectionMatrix()
      renderer.setSize(mount.clientWidth, mount.clientHeight)
    }
    window.addEventListener('resize', onResize)

    materialRef.current = material
    cameraRef.current = camera
    controlsRef.current = controls

    return () => {
      cancelAnimationFrame(frameId)
      window.removeEventListener('resize', onResize)
      controls.dispose()
      geometry.dispose()
      material.dispose()
      renderer.dispose()
      mount.removeChild(renderer.domElement)
    }
  }, [])

    // Recolour the blade when the values or the range change
  useEffect(() => {
    const geometry = geometryRef.current
    if (!geometry) return
    applyVertexColors(geometry, values ?? fakeField(geometry), min, max)
  }, [values, min, max])



    // Add one marker per sensor to the scene
  useEffect(() => {
    const scene = sceneRef.current
    if (!scene) return
    const group = createSensorGroup(sensorPositions)
    if (!group) return
    scene.add(group)
    sensorGroupRef.current = group
    return () => {
      scene.remove(group)
      disposeSensorGroup(group)
      sensorGroupRef.current = null
    }
  }, [sensorPositions])

  // Show or hide the markers
  useEffect(() => {
    if (sensorGroupRef.current) sensorGroupRef.current.visible = showSensors
  }, [showSensors, sensorPositions])

  
  // Wireframe on/off (used on Day 4)
  useEffect(() => {
    if (materialRef.current) materialRef.current.wireframe = wireframe
  }, [wireframe])

  // Reset camera when resetKey changes (used on Day 4)
  useEffect(() => {
    const camera = cameraRef.current
    const controls = controlsRef.current
    if (!camera || !controls) return
    camera.position.copy(HOME_POSITION)
    controls.target.copy(HOME_TARGET)
    controls.update()
  }, [resetKey])

  return <div className="viewer" ref={mountRef} />
}