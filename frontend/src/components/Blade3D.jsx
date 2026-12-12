import { useEffect, useRef } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { createBladeGeometry } from './bladeGeometry.js'

export default function Blade3D() {
  const mountRef = useRef(null)

  useEffect(() => {
    const el = mountRef.current
    const scene = new THREE.Scene()
    const camera = new THREE.PerspectiveCamera(45, 1, 0.1, 100)
    camera.position.set(6, 4, 9)

    const renderer = new THREE.WebGLRenderer({ antialias: true })
    renderer.setPixelRatio(window.devicePixelRatio)
    renderer.setClearColor(0x0b1220)
    el.appendChild(renderer.domElement)

    const geometry = createBladeGeometry()
    geometry.center()
    const material = new THREE.MeshStandardMaterial({
      color: 0x9fb3c8,
      metalness: 0.4,
      roughness: 0.45,
      side: THREE.DoubleSide,
    })
    scene.add(new THREE.Mesh(geometry, material))
    scene.add(new THREE.HemisphereLight(0xffffff, 0x223344, 1.5))
    const sun = new THREE.DirectionalLight(0xffffff, 2)
    sun.position.set(5, 8, 6)
    scene.add(sun)

    const controls = new OrbitControls(camera, renderer.domElement)

    const resize = () => {
      const { clientWidth: w, clientHeight: h } = el
      renderer.setSize(w, h)
      camera.aspect = w / Math.max(h, 1)
      camera.updateProjectionMatrix()
    }
    const observer = new ResizeObserver(resize)
    observer.observe(el)
    resize()
    renderer.setAnimationLoop(() => renderer.render(scene, camera))

    return () => {
      renderer.setAnimationLoop(null)
      observer.disconnect()
      controls.dispose()
      geometry.dispose()
      material.dispose()
      renderer.dispose()
      el.removeChild(renderer.domElement)
    }
  }, [])

  return <div ref={mountRef} className="viewer" />
}