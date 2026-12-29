"use client"

import { useEffect } from "react"
import { usePathname, useRouter } from "next/navigation"
import { sessionIsValid } from "@/lib/mock-api"

const PUBLIC_PATHS = ["/", "/auth"]

// Redirige a /auth cuando no hay sesión. La protección real está en el backend.
export function AuthGuard() {
  const pathname = usePathname()
  const router = useRouter()

  useEffect(() => {
    if (PUBLIC_PATHS.includes(pathname)) return
    sessionIsValid().then((ok) => {
      if (!ok) router.replace("/auth")
    })
  }, [pathname, router])

  return null
}
