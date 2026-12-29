"use client"

import { useState } from "react"
import {
  AlertDialog, AlertDialogAction, AlertDialogCancel, AlertDialogContent, AlertDialogDescription,
  AlertDialogFooter, AlertDialogHeader, AlertDialogTitle, AlertDialogTrigger,
} from "@/components/ui/alert-dialog"
import { Button } from "@/components/ui/button"
import { finishAnalysis } from "@/lib/mock-api"

export function FinishAnalysisButton({ className }: { className?: string }) {
  const [busy, setBusy] = useState(false)

  const finish = async () => {
    setBusy(true)
    const deleted = await finishAnalysis()
    if (!deleted) {
      window.alert("Se cerró la sesión, pero no se pudo confirmar el borrado en el servidor. Avise al equipo del GobLab.")
    }
    // Recarga completa: descarta también lo que las páginas tenían en memoria
    window.location.replace("/auth")
  }

  return (
    <AlertDialog>
      <AlertDialogTrigger asChild>
        <Button className={className} disabled={busy}>
          {busy ? "Borrando..." : "Finalizar análisis"}
        </Button>
      </AlertDialogTrigger>
      <AlertDialogContent>
        <AlertDialogHeader>
          <AlertDialogTitle>¿Finalizar el análisis?</AlertDialogTitle>
          <AlertDialogDescription>
            Se borrarán el modelo, los datos, los documentos y las explicaciones de esta sesión, y volverá al
            inicio de sesión. No se puede deshacer: descargue antes su reporte si lo necesita.
          </AlertDialogDescription>
        </AlertDialogHeader>
        <AlertDialogFooter>
          <AlertDialogCancel>Cancelar</AlertDialogCancel>
          <AlertDialogAction onClick={finish}>Finalizar y borrar</AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  )
}
