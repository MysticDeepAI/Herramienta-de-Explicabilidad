"use client"

import type React from "react"
import { useEffect, useState } from "react"
import { useRouter } from "next/navigation"
import { authRequired, login } from "@/lib/mock-api"
import Link from "next/link"
import { Button } from "@/components/ui/button"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import { ArrowLeft } from "lucide-react"
import { Navbar } from "@/components/navbar"

export default function AuthPage() {
  const router = useRouter()
  const [required, setRequired] = useState<boolean | null>(null)
  const [username, setUsername] = useState("")
  const [password, setPassword] = useState("")
  const [error, setError] = useState("")
  const [busy, setBusy] = useState(false)

  useEffect(() => {
    authRequired().then(setRequired).catch((e) => setError(e.message))
  }, [])

  const handleLogin = async (e: React.FormEvent) => {
    e.preventDefault()
    setBusy(true)
    setError("")
    try {
      await login(username.trim(), password)
      router.push("/profile-select")
    } catch (err) {
      setError(err instanceof Error ? err.message : "No se pudo iniciar sesión")
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="min-h-screen bg-background">
      <Navbar />

      <main className="container px-4 py-16">
        <div className="max-w-md mx-auto space-y-8">
          <div className="text-center space-y-2">
            <h1 className="text-3xl font-bold">Acceso</h1>
            <p className="text-muted-foreground">Inicie sesión para comenzar su análisis</p>
          </div>

          <Card>
            <CardHeader>
              <CardTitle>Autenticación</CardTitle>
              <CardDescription>Use las credenciales que le entregó el equipo del GobLab</CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              {required === false ? (
                <Button className="w-full" asChild>
                  <Link href="/profile-select">Continuar</Link>
                </Button>
              ) : (
                <form className="space-y-4" onSubmit={handleLogin}>
                  <div className="space-y-2">
                    <Label htmlFor="username">Usuario</Label>
                    <Input id="username" autoComplete="username" required value={username} onChange={(e) => setUsername(e.target.value)} />
                  </div>
                  <div className="space-y-2">
                    <Label htmlFor="password">Contraseña</Label>
                    <Input id="password" type="password" autoComplete="current-password" required value={password} onChange={(e) => setPassword(e.target.value)} />
                  </div>
                  <Button type="submit" className="w-full" disabled={busy || required === null}>
                    {busy ? "Ingresando..." : "Ingresar"}
                  </Button>
                </form>
              )}
              {error && <p role="alert" className="text-sm text-destructive">{error}</p>}
            </CardContent>
          </Card>

          <div className="text-center">
            <Button variant="ghost" asChild>
              <Link href="/">
                <ArrowLeft className="mr-2 h-4 w-4" />
                Retornar a inicio
              </Link>
            </Button>
          </div>
        </div>
      </main>
    </div>
  )
}
